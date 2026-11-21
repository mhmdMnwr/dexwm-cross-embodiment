"""Simulate a few random pushes with each hand in SAPIEN and write an interactive 3D viewer.

No trained model needed: these are the same kind of episodes the world model is trained on.
    python view_hands.py --out outputs/hands_3d.html --episodes 2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym
import numpy as np
import torch
import yaml

import envs  # noqa: F401
from planning.primitives import build_push_qpos_batch, compute_box_approach_xy, sample_finger_postures
from viz3d import EpisodeRecorder, hand_mesh_payload, write_viewer_html

HANDS = {"ability_hand": ("dexwm_ability_hand_right", "Ability Hand (6 DoF)"),
         "xhand": ("dexwm_xhand_right", "XHand (12 DoF)")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/push_box.yaml")
    ap.add_argument("--hands", nargs="+", default=list(HANDS))
    ap.add_argument("--episodes", type=int, default=2, help="pushes per hand")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="outputs/hands_3d.html")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(Path(__file__).resolve().parent / args.config))
    t, dc = cfg["task"], cfg["data_collection"]

    episodes, meshes = [], {}
    for hand in args.hands:
        uid, pretty = HANDS[hand]
        env = gym.make("DexPushBox-v1", num_envs=1, obs_mode="state_dict", control_mode="pd_joint_pos",
                       render_backend="none", robot_uids=uid, box_half_size=t["box_half_size"],
                       num_hand_particles=t["num_hand_particles"], num_object_particles=t["num_object_particles"])
        u = env.unwrapped
        meshes[hand] = hand_mesh_payload(u.hand_fk)
        rng = np.random.default_rng(args.seed)
        for k in range(args.episodes):
            u.reset(seed=args.seed + k, options={"init_box_xy_yaw": [0.0, 0.0, float(rng.uniform(-0.6, 0.6))],
                                                 "goal_box_xy_yaw": [0.0, 0.0, 0.0]})
            finger_q = sample_finger_postures(hand, 1, rng, min_fingers=2, max_fingers=5)[0]
            theta = float(rng.uniform(-np.pi, np.pi))
            yaw = theta + float(rng.uniform(-0.4, 0.4))
            start = compute_box_approach_xy(u.get_sim_object_particles_np()[:, :2], u.hand_fk, theta, yaw,
                                            finger_q, lat_offset=float(rng.uniform(-0.02, 0.02)), gap=0.012,
                                            clearance=dc["z_push_clearance"])
            step = np.array([np.cos(theta), np.sin(theta)], np.float32) * dc["action_step_size"]
            deltas = np.tile(step, (args.steps, 1)) + rng.normal(0, dc["action_noise_std"], (args.steps, 2)).astype(np.float32)
            q = build_push_qpos_batch(u.hand_fk, torch.tensor(start)[None], torch.tensor([yaw], dtype=torch.float32),
                                      torch.tensor(finger_q)[None], torch.tensor(deltas)[None],
                                      clearance=dc["z_push_clearance"])[0].numpy()

            rec = EpisodeRecorder(u, f"{pretty}: random push {k + 1}")
            rec.wrap_env_step()
            u.safe_reposition(q[0])          # approach: lift, move, lower (not used for training)
            for s in range(args.steps):      # the push itself (this is what training data records)
                u.step_actuated_qpos(q[s + 1])
            moved = float(np.linalg.norm(rec.frames[-1]["box"][3::4][:2] - np.array(rec.frames[0]["box"][3::4][:2])))
            episodes.append(rec.episode(hand, notes=f"Training-style episode: approach, then a noisy straight "
                                                            f"push. Box moved {100 * moved:.1f} cm.", show_goal=False))
            print(f"[{hand}] episode {k + 1}: {len(rec.frames)} frames, box moved {100 * moved:.1f} cm")
        env.close()

    out = write_viewer_html(episodes, meshes, Path(args.out), "Dexterous hands 3D viewer")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB) - open it in a browser")


if __name__ == "__main__":
    main()
