"""Verify real SAPIEN PhysX contact moves the box for both Ability Hand and XHand."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym
import numpy as np
import pytest
import torch

import envs  # noqa: F401
from planning.primitives import build_push_qpos_batch, compute_box_approach_xy, sample_finger_postures


@pytest.mark.parametrize("hand_name", ["ability_hand", "xhand"])
def test_real_sapien_push_moves_box(hand_name: str):
    robot_uid = "dexwm_ability_hand_right" if hand_name == "ability_hand" else "dexwm_xhand_right"
    env = gym.make(
        "DexPushBox-v1",
        num_envs=1,
        obs_mode="state_dict",
        control_mode="pd_joint_pos",
        render_mode=None,
        render_backend="none",  # headless: Colab GPUs have no Vulkan
        robot_uids=robot_uid,
    )
    uenv = env.unwrapped
    try:
        uenv.reset(seed=7, options={"init_box_xy_yaw": [0.0, 0.0, 0.0]})
        hand_fk = uenv.hand_fk
        rng = np.random.default_rng(7)
        finger_q = sample_finger_postures(hand_name, 1, rng, min_fingers=4, max_fingers=5)[0]

        obj_0 = uenv.get_sim_object_particles_np()
        start_xy = compute_box_approach_xy(
            obj_0[:, :2], hand_fk, theta=0.0, yaw=0.0, finger_q=finger_q, lat_offset=0.0, gap=0.010
        )
        deltas = np.tile(np.array([[0.015, 0.0]], dtype=np.float32), (12, 1))
        q_traj = build_push_qpos_batch(
            hand_fk,
            contact_start_xy=torch.tensor(start_xy).unsqueeze(0),
            yaw=torch.tensor([0.0], dtype=torch.float32),
            finger_q=torch.tensor(finger_q).unsqueeze(0),
            step_deltas_xy=torch.tensor(deltas).unsqueeze(0),
        )[0].cpu().numpy()

        uenv.safe_reposition(q_traj[0])
        obj_start = uenv.get_sim_object_particles_np()
        for t in range(12):
            h_pts, o_pts, _ = uenv.step_actuated_qpos(q_traj[t + 1])
            assert np.isfinite(h_pts).all() and np.isfinite(o_pts).all()

        obj_end = uenv.get_sim_object_particles_np()
        displacement = float(np.linalg.norm(obj_end.mean(0)[:2] - obj_start.mean(0)[:2]))
        assert displacement > 0.02, f"[{hand_name}] Expected box to move >2cm under real contact, got {displacement:.4f}m"
    finally:
        env.close()
