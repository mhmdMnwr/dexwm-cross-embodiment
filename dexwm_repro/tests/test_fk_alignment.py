"""Verify exact alignment between HandFK (Phi_e) and SAPIEN simulated link poses."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym
import numpy as np
import pytest
import torch

import envs  # noqa: F401


@pytest.mark.parametrize("hand_name", ["ability_hand", "xhand"])
def test_fk_matches_sapien_links(hand_name: str):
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
        uenv.reset(seed=0)
        hand_fk = uenv.hand_fk
        rng = np.random.default_rng(123)

        max_err = 0.0
        for _ in range(10):
            low = hand_fk.act_lower.cpu().numpy()
            high = hand_fk.act_upper.cpu().numpy()
            # Keep root x, y, z within reasonable tabletop bounds
            low[:3] = [-0.15, -0.15, 0.15]
            high[:3] = [0.15, 0.15, 0.35]
            low[3:6] = [-0.5, np.pi - 0.5, -np.pi]
            high[3:6] = [0.5, np.pi + 0.5, np.pi]

            q_act = rng.uniform(low, high).astype(np.float32)
            q_urdf = hand_fk.actuated_to_urdf_qpos(torch.from_numpy(q_act)).cpu().numpy()

            # Set exact robot qpos in SAPIEN (in SAPIEN's active joint order)
            q_sapien = np.zeros(len(uenv._active_joint_names), dtype=np.float32)
            for idx_u, jname in enumerate(hand_fk.all_urdf_joints):
                s_idx = uenv._active_joint_names.index(jname)
                q_sapien[s_idx] = q_urdf[idx_u]
            uenv.agent.robot.set_qpos(torch.from_numpy(q_sapien).unsqueeze(0).to(uenv.device))

            sim_pts = uenv.get_sim_hand_particles_np()
            fk_pts = hand_fk.forward_urdf(torch.from_numpy(q_urdf)).detach().cpu().numpy()

            err = float(np.max(np.linalg.norm(sim_pts - fk_pts, axis=-1)))
            max_err = max(max_err, err)

        assert max_err < 1e-4, f"[{hand_name}] FK vs SAPIEN error too high: {max_err}"
    finally:
        env.close()
