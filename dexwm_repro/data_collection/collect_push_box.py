"""Collect real SAPIEN pushing trajectories for Ability Hand (6-DoF) and XHand (12-DoF)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import h5py
import numpy as np
import torch
from tqdm import tqdm
import yaml

import gymnasium as gym
from embodiments.hand_fk import HAND_SPECS  # noqa: E402
import envs  # noqa: F401 - registers DexPushBox-v1
from planning.primitives import (
    build_push_qpos_batch,
    compute_box_approach_xy,
    sample_finger_postures,
)


def collect_hand_trajectories(
    cfg: dict,
    hand_name: str,
    out_path: Path,
    num_trajs: int,
    steps_per_traj: int,
    seed: int = 42,
) -> Path:
    task_cfg = cfg["task"]
    dc_cfg = cfg["data_collection"]
    robot_uid = HAND_SPECS[hand_name].uid

    env = gym.make(
        "DexPushBox-v1",
        num_envs=1,
        obs_mode="state_dict",
        control_mode="pd_joint_pos",
        render_mode=None,
        render_backend="none",  # headless: Colab GPUs have no Vulkan
        robot_uids=robot_uid,
        box_half_size=task_cfg["box_half_size"],
        box_density=task_cfg["box_density"],
        box_static_friction=task_cfg["box_static_friction"],
        box_dynamic_friction=task_cfg["box_dynamic_friction"],
        num_hand_particles=task_cfg["num_hand_particles"],
        num_object_particles=task_cfg["num_object_particles"],
        control_freq=task_cfg["control_freq"],
        sim_freq=task_cfg["sim_freq"],
    )
    uenv = env.unwrapped
    hand_fk = uenv.hand_fk
    rng = np.random.default_rng(seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    contact_moved_count = 0

    with h5py.File(out_path, "w") as h5f:
        h5f.attrs["hand_name"] = hand_name
        h5f.attrs["num_trajectories"] = num_trajs
        h5f.attrs["steps_per_trajectory"] = steps_per_traj

        for ep in tqdm(range(num_trajs), desc=f"Collecting {hand_name}"):
            bx = float(rng.uniform(-0.08, 0.08))
            by = float(rng.uniform(-0.08, 0.08))
            byaw = float(rng.uniform(-np.pi, np.pi))
            uenv.reset(
                seed=int(seed + ep),
                options={"init_box_xy_yaw": [bx, by, byaw], "goal_box_xy_yaw": [0.0, 0.0, 0.0]},
            )

            # Random finger posture (1..5 fingers), approach angle, lateral offset, and yaw
            finger_q = sample_finger_postures(hand_name, 1, rng, min_fingers=1, max_fingers=5)[0]
            theta = float(rng.uniform(-np.pi, np.pi))
            yaw = float(theta + rng.uniform(-0.6, 0.6))
            lat_offset = float(rng.uniform(-0.045, 0.045))

            obj_pts_0 = uenv.get_sim_object_particles_np()
            start_contact_xy = compute_box_approach_xy(
                obj_pts_0[:, :2],
                hand_fk,
                theta=theta,
                yaw=yaw,
                finger_q=finger_q,
                lat_offset=lat_offset,
                gap=float(rng.uniform(0.008, 0.022)),
                clearance=dc_cfg["z_push_clearance"],
            )

            # Build straight-line + Gaussian noise trajectory in x-y plane (Section III-D)
            u_vec = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
            step_mag = float(rng.uniform(0.7, 1.3)) * dc_cfg["action_step_size"]
            base_deltas = np.tile(u_vec * step_mag, (steps_per_traj, 1))
            noise = rng.normal(0.0, dc_cfg["action_noise_std"], size=(steps_per_traj, 2)).astype(np.float32)
            step_deltas = base_deltas + noise

            q_traj = build_push_qpos_batch(
                hand_fk=hand_fk,
                contact_start_xy=torch.tensor(start_contact_xy).unsqueeze(0),
                yaw=torch.tensor([yaw], dtype=torch.float32),
                finger_q=torch.tensor(finger_q).unsqueeze(0),
                step_deltas_xy=torch.tensor(step_deltas).unsqueeze(0),
                clearance=dc_cfg["z_push_clearance"],
            )[0].cpu().numpy()  # [T+1, 6 + dof]

            # Reposition safely to q_traj[0] above/beside the box before starting push recording
            uenv.safe_reposition(q_traj[0])

            obj_seq = [uenv.get_sim_object_particles_np()]
            hand_seq = [uenv.get_sim_hand_particles_np()]
            qpos_seq = [uenv.get_urdf_qpos_np()]

            for t in range(steps_per_traj):
                h_pts, o_pts, q_u = uenv.step_actuated_qpos(q_traj[t + 1])
                hand_seq.append(h_pts)
                obj_seq.append(o_pts)
                qpos_seq.append(q_u)

            obj_arr = np.stack(obj_seq, axis=0)
            hand_arr = np.stack(hand_seq, axis=0)
            qpos_arr = np.stack(qpos_seq, axis=0)

            disp = float(np.linalg.norm(obj_arr[-1].mean(0) - obj_arr[0].mean(0)))
            if disp > 0.005:
                contact_moved_count += 1

            grp = h5f.create_group(f"traj_{ep:04d}")
            grp.create_dataset("obj_particles", data=obj_arr, dtype=np.float32)
            grp.create_dataset("hand_particles", data=hand_arr, dtype=np.float32)
            grp.create_dataset("qpos", data=qpos_arr, dtype=np.float32)

    env.close()
    print(f"[{hand_name}] Saved {num_trajs} trajs to {out_path} ({contact_moved_count}/{num_trajs} moved box > 5mm)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/push_box.yaml")
    parser.add_argument("--hands", nargs="+", default=["ability_hand", "xhand"])
    parser.add_argument("--num-trajs", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default="data/push_box")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    num_trajs = args.num_trajs or cfg["data_collection"]["num_trajectories_per_hand"]
    steps = args.steps or cfg["data_collection"]["steps_per_trajectory"]
    out_dir = Path(args.out_dir)

    for idx, hand in enumerate(args.hands):
        collect_hand_trajectories(
            cfg=cfg,
            hand_name=hand,
            out_path=out_dir / f"{hand}_push_box.h5",
            num_trajs=num_trajs,
            steps_per_traj=steps,
            seed=args.seed + idx * 10000,
        )


if __name__ == "__main__":
    main()
