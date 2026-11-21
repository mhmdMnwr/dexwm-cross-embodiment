"""End-to-end test: real SAPIEN collection -> DPI-Net training -> real closed-loop MPC."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml

from data_collection.collect_push_box import collect_hand_trajectories
from eval_mpc import eval_closed_loop
from train import train_world_model


def test_end_to_end_collect_train_mpc(tmp_path: Path):
    with open(Path(__file__).resolve().parent.parent / "configs" / "push_box.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpts"
    mpc_dir = tmp_path / "mpc"

    # Collect 4 real trajectories per hand (15 steps each) for fast verification
    for i, hand in enumerate(["ability_hand", "xhand"]):
        collect_hand_trajectories(
            cfg=cfg,
            hand_name=hand,
            out_path=data_dir / f"{hand}_push_box.h5",
            num_trajs=4,
            steps_per_traj=15,
            seed=100 + i,
        )

    best_ckpt = train_world_model(
        cfg=cfg,
        data_dir=data_dir,
        out_dir=ckpt_dir,
        mode="cotrain_both",
        epochs_override=5,
        batch_size_override=8,
        rollout_steps_override=4,
    )
    assert best_ckpt.exists()

    # Run closed-loop MPC on BOTH hands using the single trained checkpoint (micro-batched for 2GB VRAM)
    for i, hand in enumerate(["ability_hand", "xhand"]):
        res = eval_closed_loop(
            cfg=cfg,
            ckpt_path=best_ckpt,
            hand_name=hand,
            out_dir=mpc_dir,
            init_xy_yaw=[0.0, 0.0, 0.0],
            goal_xy_yaw=[0.05, 0.0, 0.0],
            max_cycles=2,
            rollout_chunk_size=32,
            num_samples=40,
            num_iters=3,
            save_video=False,
            seed=i,
        )
        assert len(res["cycles"]) == 3
        assert np.isfinite(res["final_cd_plus_emd"])


def test_batched_approach_matches_scalar():
    from embodiments.hand_fk import HandFK
    from planning.primitives import (
        compute_box_approach_xy,
        compute_box_approach_xy_batch,
        sample_finger_postures,
    )

    rng = np.random.default_rng(3)
    obj_xy = rng.uniform(-0.05, 0.05, size=(100, 2)).astype(np.float32)
    for hand in ["ability_hand", "xhand"]:
        fk = HandFK(hand, num_particles=50, device="cpu")
        B = 8
        th = rng.uniform(-np.pi, np.pi, B).astype(np.float32)
        yaw = (th + rng.uniform(-0.5, 0.5, B)).astype(np.float32)
        lat = rng.uniform(-0.04, 0.04, B).astype(np.float32)
        fq = sample_finger_postures(hand, B, rng, min_fingers=1, max_fingers=5)
        got = compute_box_approach_xy_batch(obj_xy, fk, th, yaw, fq, lat, gap=0.012)
        for i in range(B):
            ref = compute_box_approach_xy(obj_xy, fk, float(th[i]), float(yaw[i]), fq[i], float(lat[i]), gap=0.012)
            np.testing.assert_allclose(got[i], ref, atol=1e-5)
