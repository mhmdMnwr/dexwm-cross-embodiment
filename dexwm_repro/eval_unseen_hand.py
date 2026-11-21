"""Zero-shot test: score a trained world model on pushes made by a hand it never saw in training.

    python data_collection/collect_push_box.py --hands allegro --num-trajs 100 --steps 25 --seed 4242 --out-dir data/unseen
    python eval_unseen_hand.py --checkpoint checkpoints/push_box/dpi_net_cotrain_both_best.pt --data data/unseen/allegro_push_box.h5

Reports the 5-step rollout MSE (as in training) against the "box stays still" baseline, and the open-loop
error of the box centre after 5 and 25 steps.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.dataset import ParticleRolloutDataset
from models.dpi_net import DPINet, WorldModelConfig
from train import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--hand", default="allegro")
    ap.add_argument("--out", default="outputs/unseen_hand_eval.json")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = DPINet(WorldModelConfig(**ckpt["world_model_config"])).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    ds = ParticleRolloutDataset([(args.hand, args.data)], rollout_steps=5, split="val", val_split=1.0)
    res = evaluate(model, DataLoader(ds, batch_size=16), torch.device("cpu"))

    err5, err25, still5, moved = [], [], [], []
    with h5py.File(args.data) as f, torch.no_grad():
        for key in f:
            obj, hand = f[key]["obj_particles"][()], f[key]["hand_particles"][()]
            pred = [obj[0]]
            for t in range(len(hand) - 1):
                pred.append(model.forward_step(torch.tensor(pred[-1])[None], torch.tensor(hand[t])[None],
                                               torch.tensor(hand[t + 1] - hand[t])[None])[0].numpy())
            c = lambda a: a.mean(0)
            err5.append(np.linalg.norm(c(pred[5]) - c(obj[5])))
            err25.append(np.linalg.norm(c(pred[-1]) - c(obj[-1])))
            still5.append(np.linalg.norm(c(obj[5]) - c(obj[0])))
            moved.append(np.linalg.norm(c(obj[-1]) - c(obj[0])))

    out = {
        "hand": args.hand,
        "pushes": len(err5),
        "mse_5step": res["mse"],
        "still_box_mse_5step": res["static_mse"],
        "ratio": res["static_mse"] / res["mse"],
        "centre_error_5_cm": 100 * float(np.mean(err5)),
        "still_box_5_cm": 100 * float(np.mean(still5)),
        "centre_error_25_cm": 100 * float(np.mean(err25)),
        "box_moved_25_cm": 100 * float(np.mean(moved)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
