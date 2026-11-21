"""Closed-loop MPC evaluation in real SAPIEN physics using a trained DPI-Net checkpoint."""

import argparse
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from typing import List
import imageio.v2 as imageio
import numpy as np
import torch
import yaml

import gymnasium as gym
from embodiments.hand_fk import HAND_SPECS  # noqa: E402
import envs  # noqa: F401
from models.dpi_net import DPINet, WorldModelConfig
from models.losses import chamfer_distance, emd_distance
from planning.mpc_planner import SamplingMPCPlanner


def k_goal_str(g) -> str:
    return f"x={g[0]:+.2f} y={g[1]:+.2f} yaw={np.degrees(g[2]):+.0f}deg"


def eval_closed_loop(
    cfg: dict,
    ckpt_path: Path,
    hand_name: str,
    out_dir: Path,
    init_xy_yaw: List[float],
    goal_xy_yaw: List[float],
    max_cycles: int,
    rollout_chunk_size: int,
    num_samples: int,
    num_iters: int,
    save_video: bool = True,
    seed: int = 0,
    policy: str = "mpc",
    sapien_video: bool = False,
    tag: str = "",
) -> dict:
    assert policy in ("mpc", "random", "noop")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    wm_cfg = WorldModelConfig(**ckpt["world_model_config"])
    model = DPINet(wm_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    task_cfg = cfg["task"]
    mpc_cfg = cfg["mpc"]
    robot_uid = HAND_SPECS[hand_name].uid

    env = gym.make(
        "DexPushBox-v1",
        num_envs=1,
        obs_mode="state_dict",
        control_mode="pd_joint_pos",
        render_mode="rgb_array" if sapien_video else None,
        render_backend="gpu" if sapien_video else "none",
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
    uenv.reset(
        seed=seed,
        options={"init_box_xy_yaw": init_xy_yaw, "goal_box_xy_yaw": goal_xy_yaw},
    )

    planner = SamplingMPCPlanner(
        model=model,
        hand_fk=uenv.hand_fk,
        num_samples=num_samples,
        horizon=mpc_cfg["horizon"],
        num_iters=num_iters,
        cd_weight=mpc_cfg["cost_weights"]["cd"],
        emd_weight=mpc_cfg["cost_weights"]["emd"],
        elite_frac=mpc_cfg["elite_frac"],
        rollout_chunk_size=rollout_chunk_size,
        clearance=cfg["data_collection"]["z_push_clearance"],
        seed=seed,
        random_policy=(policy == "random"),
    )

    goal_pts = uenv.get_goal_particles_np()
    goal_t = torch.tensor(goal_pts, dtype=torch.float32, device=device).unsqueeze(0)

    def measure_error(obj_pts_np: np.ndarray) -> tuple[float, float, float]:
        obj_t = torch.tensor(obj_pts_np, dtype=torch.float32, device=device).unsqueeze(0)
        cd = float(chamfer_distance(obj_t, goal_t).item())
        emd = float(emd_distance(obj_t, goal_t).item())
        return cd, emd, cd + emd

    frames = []
    if sapien_video:
        frames.append(uenv.render()[0].cpu().numpy())

    # Record every physics step (incl. repositioning) for the 3D particle animation
    hand_log = [uenv.get_sim_hand_particles_np()]
    obj_log = [uenv.get_sim_object_particles_np()]
    _orig_step = uenv.step_actuated_qpos

    def _logged_step(q):
        out = _orig_step(q)
        hand_log.append(out[0])
        obj_log.append(out[1])
        return out

    uenv.step_actuated_qpos = _logged_step

    recorder = None
    if save_video:
        from viz3d import EpisodeRecorder

        recorder = EpisodeRecorder(uenv, f"{hand_name} / {policy}  (goal {k_goal_str(goal_xy_yaw)})")
        recorder.wrap_env_step()

    init_cd, init_emd, init_tot = measure_error(uenv.get_sim_object_particles_np())
    cycle_logs = [
        {"cycle": 0, "cd": init_cd, "emd": init_emd, "cd_plus_emd": init_tot}
    ]
    print(f"[{hand_name}] Cycle 00 (init) | CD={init_cd:.5f}, EMD={init_emd:.5f}, CD+EMD={init_tot:.5f}")

    exec_steps = int(mpc_cfg["exec_steps"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for cycle in range(1, max_cycles + 1):
        curr_obj = uenv.get_sim_object_particles_np()
        curr_q_urdf = uenv.get_urdf_qpos_np()
        if policy == "noop":
            break
        plan = planner.plan_cycle(curr_obj, curr_q_urdf, goal_pts, allow_reposition=True)

        if plan.needs_reposition:
            uenv.safe_reposition(plan.q_act_traj[0])
            if sapien_video:
                frames.append(uenv.render()[0].cpu().numpy())

        for s in range(exec_steps):
            uenv.step_actuated_qpos(plan.q_act_traj[s + 1])
            if sapien_video:
                frames.append(uenv.render()[0].cpu().numpy())

        new_obj = uenv.get_sim_object_particles_np()
        cd, emd, tot = measure_error(new_obj)
        cycle_logs.append(
            {
                "cycle": cycle,
                "cd": cd,
                "emd": emd,
                "cd_plus_emd": tot,
                "pred_cost": plan.best_cost,
                "repositioned": plan.needs_reposition,
            }
        )
        print(
            f"[{hand_name}/{policy}] Cycle {cycle:02d} | CD={cd:.5f}, EMD={emd:.5f}, CD+EMD={tot:.5f} "
            f"(pred_J={plan.best_cost:.5f}, repo={plan.needs_reposition})"
        )
        if tot < 0.010:
            print(f"[{hand_name}] Reached target threshold (< 0.010m) at cycle {cycle}!")
            break

    episode_3d = None
    if recorder is not None:  # build before env.close(): it reads live SAPIEN poses
        episode_3d = recorder.episode(
            hand_name, notes=f"{policy}: CD+EMD to goal {init_tot:.3f} -> {cycle_logs[-1]['cd_plus_emd']:.3f} m"
        )
        episode_3d["policy"] = policy
    env.close()

    stem = f"{policy}_{hand_name}{tag}"
    if sapien_video and frames:
        video_path = out_dir / f"{stem}_sapien.mp4"
        imageio.mimsave(video_path, frames, fps=10)
        print(f"Saved SAPIEN rollout video to {video_path}")
    if save_video:
        from viz import render_particle_animation

        gif = render_particle_animation(
            hand_log, obj_log, goal_pts, out_dir / f"{stem}_3d.gif", title=f"{hand_name} / {policy}"
        )
        print(f"Saved 3D particle animation to {gif}")
        from viz3d import save_episode

        save_episode(episode_3d, out_dir / f"{stem}_episode.json")

    result = {
        "hand_name": hand_name,
        "policy": policy,
        "checkpoint": str(ckpt_path),
        "init_xy_yaw": list(init_xy_yaw),
        "goal_xy_yaw": list(goal_xy_yaw),
        "init_cd_plus_emd": init_tot,
        "final_cd": cycle_logs[-1]["cd"],
        "final_emd": cycle_logs[-1]["emd"],
        "final_cd_plus_emd": cycle_logs[-1]["cd_plus_emd"],
        "best_cd_plus_emd": min(c["cd_plus_emd"] for c in cycle_logs),
        "cycles": cycle_logs,
    }
    with open(out_dir / f"metrics_{stem}.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/push_box.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--hands", nargs="+", default=["ability_hand", "xhand"])
    parser.add_argument("--out-dir", type=str, default="outputs/mpc")
    parser.add_argument("--init-pose", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    parser.add_argument("--goal-pose", nargs=3, type=float, default=[0.08, 0.05, 0.785])
    parser.add_argument("--max-cycles", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--num-iters", type=int, default=None)
    parser.add_argument("--rollout-chunk-size", type=int, default=None)
    parser.add_argument("--no-video", action="store_true", help="skip the 3D particle animation")
    parser.add_argument("--sapien-video", action="store_true", help="also render SAPIEN meshes (needs Vulkan + CUDA torch)")
    parser.add_argument("--policy", nargs="+", default=["mpc"], choices=["mpc", "random", "noop"])
    parser.add_argument("--trials", type=int, default=1, help="N>1: N random goals (same for every hand/policy)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    mpc_cfg = cfg["mpc"]
    goals = []
    for k in range(args.trials):
        if args.trials == 1:
            goals.append(list(args.goal_pose))
        else:
            g = np.random.default_rng(1000 + k)
            ang = g.uniform(-np.pi, np.pi)
            dist = g.uniform(0.06, 0.10)
            goals.append([args.init_pose[0] + dist * np.cos(ang), args.init_pose[1] + dist * np.sin(ang), float(g.uniform(-0.8, 0.8))])

    for k, goal in enumerate(goals):
        for policy in args.policy:
            for idx, hand in enumerate(args.hands):
                eval_closed_loop(
                    cfg=cfg,
                    ckpt_path=Path(args.checkpoint),
                    hand_name=hand,
                    out_dir=Path(args.out_dir),
                    init_xy_yaw=args.init_pose,
                    goal_xy_yaw=goal,
                    max_cycles=args.max_cycles or mpc_cfg["max_plan_cycles"],
                    rollout_chunk_size=args.rollout_chunk_size or mpc_cfg["rollout_chunk_size"],
                    num_samples=args.num_samples or mpc_cfg["num_samples"],
                    num_iters=args.num_iters or mpc_cfg["num_iters"],
                    save_video=not args.no_video and k == 0,  # animate the first goal only
                    seed=args.seed + idx + 100 * k,
                    policy=policy,
                    sapien_video=args.sapien_video and k == 0,
                    tag=f"_g{k}" if args.trials > 1 else "",
                )


if __name__ == "__main__":
    main()
