"""Train DPI-Net cross-embodiment world model on real simulated trajectories (Colab or local)."""

import argparse
import sys
import json
import os
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from models.dataset import ParticleRolloutDataset
from models.dpi_net import DPINet, WorldModelConfig
from models.losses import chamfer_distance, emd_distance, position_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: DPINet,
    loader: DataLoader,
    device: torch.device,
    loss_type: str = "mse",
    compute_geo_metrics: bool = False,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_static = 0.0
    total_cd = 0.0
    total_emd = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            obj_seq = batch["obj_seq"].to(device)    # [B, K+1, N_o, 3]
            hand_seq = batch["hand_seq"].to(device)  # [B, K+1, N_e, 3]
            pred_seq = model.rollout(obj_seq[:, 0], hand_seq)  # [B, K, N_o, 3]
            tgt_seq = obj_seq[:, 1:]

            bsz, k_steps, n_o, _ = pred_seq.shape
            pred_flat = pred_seq.reshape(bsz * k_steps, n_o, 3)
            tgt_flat = tgt_seq.reshape(bsz * k_steps, n_o, 3)

            loss = position_loss(pred_flat, tgt_flat, loss_type=loss_type)
            mse = torch.nn.functional.mse_loss(pred_flat, tgt_flat)
            total_loss += float(loss.item())
            total_mse += float(mse.item())
            # Trivial baseline: 'the object never moves'. The model must beat this to be useful.
            static_flat = obj_seq[:, :1].expand(-1, k_steps, -1, -1).reshape(bsz * k_steps, n_o, 3)
            total_static += float(torch.nn.functional.mse_loss(static_flat, tgt_flat).item())
            if compute_geo_metrics:
                total_cd += float(chamfer_distance(pred_flat, tgt_flat).item())
                total_emd += float(emd_distance(pred_flat, tgt_flat).item())
            n_batches += 1

    if n_batches == 0:
        return {"loss": float("nan"), "mse": float("nan")}
    res = {
        "loss": total_loss / n_batches,
        "mse": total_mse / n_batches,
        "static_mse": total_static / n_batches,
    }
    if compute_geo_metrics:
        res["cd"] = total_cd / n_batches
        res["emd"] = total_emd / n_batches
        res["cd_plus_emd"] = res["cd"] + res["emd"]
    return res


def resolve_datasets(data_dir: Path, mode: str) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    ability_h5 = str(data_dir / "ability_hand_push_box.h5")
    xhand_h5 = str(data_dir / "xhand_push_box.h5")
    if mode == "cotrain_both":
        train_files = [("ability_hand", ability_h5), ("xhand", xhand_h5)]
        eval_files = train_files
    elif mode == "ability_only":
        train_files = [("ability_hand", ability_h5)]
        eval_files = [("ability_hand", ability_h5), ("xhand", xhand_h5)]
    elif mode == "xhand_only":
        train_files = [("xhand", xhand_h5)]
        eval_files = [("xhand", xhand_h5), ("ability_hand", ability_h5)]
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return train_files, eval_files


def train_world_model(
    cfg: dict,
    data_dir: Path,
    out_dir: Path,
    mode: str = "cotrain_both",
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    rollout_steps_override: Optional[int] = None,
    loss_type_override: Optional[str] = None,
    device_str: str = "auto",
) -> Path:
    set_seed(cfg["training"]["seed"])
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = cfg["training"]
    model_cfg_dict = cfg["model"]
    graph_cfg = cfg["graph"]

    rollout_steps = rollout_steps_override or train_cfg["rollout_steps"]
    batch_size = batch_size_override or train_cfg["batch_size"]
    epochs = epochs_override or train_cfg["epochs"]
    loss_type = loss_type_override or train_cfg["loss_type"]

    train_files, eval_files = resolve_datasets(data_dir, mode)
    train_ds = ParticleRolloutDataset(
        train_files, rollout_steps=rollout_steps, split="train",
        val_split=train_cfg["val_split"], seed=train_cfg["seed"],
    )
    val_ds = ParticleRolloutDataset(
        train_files, rollout_steps=rollout_steps, split="val",
        val_split=train_cfg["val_split"], seed=train_cfg["seed"],
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    wm_cfg = WorldModelConfig(
        r_inner=graph_cfg["r_inner"],
        r_outer=graph_cfg["r_outer"],
        max_num_neighbors=graph_cfg["max_num_neighbors"],
        hidden_size=model_cfg_dict["hidden_size"],
        n_layers=model_cfg_dict["n_layers"],
        prop_steps=model_cfg_dict["prop_steps"],
        has_rigid_motion=model_cfg_dict["has_rigid_motion"],
        rigid_only=model_cfg_dict["rigid_only"],
        euler_angle_bound=model_cfg_dict["euler_angle_bound"],
        translation_bound=model_cfg_dict["translation_bound"],
        non_rigid_scale=model_cfg_dict["non_rigid_scale"],
    )
    model = DPINet(wm_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    print(
        f"[Train] mode={mode}, device={device}, train_windows={len(train_ds)} {train_ds.embodiment_counts}, "
        f"val_windows={len(val_ds)}, rollout_steps={rollout_steps}, loss={loss_type}"
    )

    best_val_loss = float("inf")
    best_ckpt = out_dir / f"dpi_net_{mode}_best.pt"
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            obj_seq = batch["obj_seq"].to(device)
            hand_seq = batch["hand_seq"].to(device)

            optimizer.zero_grad()
            pred_seq = model.rollout(obj_seq[:, 0], hand_seq)
            tgt_seq = obj_seq[:, 1:]
            bsz, k_steps, n_o, _ = pred_seq.shape
            loss = position_loss(
                pred_seq.reshape(bsz * k_steps, n_o, 3),
                tgt_seq.reshape(bsz * k_steps, n_o, 3),
                loss_type=loss_type,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = epoch_loss / max(1, n_batches)
        val_metrics = evaluate(model, val_loader, device, loss_type=loss_type, compute_geo_metrics=False)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_mse": val_metrics["mse"],
            "val_static_mse": val_metrics["static_mse"],
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(record)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "world_model_config": wm_cfg.__dict__,
                    "task_config": cfg["task"],
                    "mode": mode,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                },
                best_ckpt,
            )

        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | train_loss={train_loss:.6e} | "
                f"val_loss={val_metrics['loss']:.6e} | val_mse={val_metrics['mse']:.6e} | "
                f"static_baseline_mse={val_metrics['static_mse']:.6e}"
            )

    # Final cross-embodiment validation (including unseen embodiment if single-hand training)
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    per_hand_eval = {}
    for emb_name, h5_path in eval_files:
        if Path(h5_path).exists():
            seen = emb_name in {n for n, _ in train_files}
            # Seen hand -> held-out val trajectories only. Unseen hand (zero-shot) -> ALL its
            # trajectories, since none of them were used for training.
            ds_emb = ParticleRolloutDataset(
                [(emb_name, h5_path)], rollout_steps=rollout_steps, split="val",
                val_split=train_cfg["val_split"] if seen else 1.0, seed=train_cfg["seed"],
            )
            dl_emb = DataLoader(ds_emb, batch_size=batch_size, shuffle=False)
            per_hand_eval[emb_name] = evaluate(
                model, dl_emb, device, loss_type=loss_type, compute_geo_metrics=True
            )
            print(f"[Eval on {emb_name}] {per_hand_eval[emb_name]}")

    # Save history JSON and curve
    with open(out_dir / f"history_{mode}.json", "w") as f:
        json.dump({"history": history, "per_hand_eval": per_hand_eval}, f, indent=2)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="train")
    ax.plot([r["epoch"] for r in history], [r["val_loss"] for r in history], label="val")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Loss ({loss_type})")
    ax.set_title(f"DPI-Net World Model Training ({mode})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"loss_curve_{mode}.png", dpi=150)
    plt.close(fig)

    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/push_box.yaml")
    parser.add_argument("--data-dir", type=str, default="data/push_box")
    parser.add_argument("--out-dir", type=str, default="checkpoints/push_box")
    parser.add_argument("--mode", type=str, default="cotrain_both", choices=["cotrain_both", "ability_only", "xhand_only"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--loss-type", type=str, default=None, choices=["mse", "cd_emd"])
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    best_ckpt = train_world_model(
        cfg=cfg,
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        mode=args.mode,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        rollout_steps_override=args.rollout_steps,
        loss_type_override=args.loss_type,
        device_str=args.device,
    )
    print(f"Saved best checkpoint to: {best_ckpt}")


if __name__ == "__main__":
    main()
