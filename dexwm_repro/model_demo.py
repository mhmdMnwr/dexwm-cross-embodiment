"""See what the trained world model does: hand motion chosen by model-based MPC, box moved by the model.

For every executed step:
  * the PLANNER (500 candidates scored by DPI-Net) decides how the hand moves,
  * the WORLD MODEL predicts where the box goes  -> solid red box in the viewer,
  * SAPIEN physics runs the same hand motion     -> grey outline ("what really happened").

Modes
  imagine : planning uses the model's own predicted box state. Physics is only shown for comparison,
            so the whole manipulation happens "in the model's head" (prediction errors accumulate).
  mpc     : normal closed-loop MPC. Before each re-plan the model is re-synced to the real box, so the
            red box shows the model's short-horizon predictions, as used on a real robot.

    python model_demo.py --checkpoint checkpoints/push_box/dpi_net_cotrain_both_best.pt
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
from models.dpi_net import DPINet, WorldModelConfig
from models.losses import chamfer_distance, emd_distance
from planning.mpc_planner import SamplingMPCPlanner
from viz3d import fit_rigid_pose, hand_mesh_payload, write_viewer_html

HANDS = {"ability_hand": ("dexwm_ability_hand_right", "Ability Hand (6 DoF)"),
         "xhand": ("dexwm_xhand_right", "XHand (12 DoF)"),
         "allegro": ("dexwm_allegro_right", "Allegro Hand (16 DoF, unseen)")}


def _flat(T: np.ndarray) -> list:
    return np.round(T, 5).reshape(-1).tolist()


def run_hand(cfg, model, hand, args, device):
    uid, pretty = HANDS[hand]
    t = cfg["task"]
    env = gym.make("DexPushBox-v1", num_envs=1, obs_mode="state_dict", control_mode="pd_joint_pos",
                   render_backend="none", robot_uids=uid, box_half_size=t["box_half_size"],
                   box_density=t["box_density"], box_static_friction=t["box_static_friction"],
                   box_dynamic_friction=t["box_dynamic_friction"], num_hand_particles=t["num_hand_particles"],
                   num_object_particles=t["num_object_particles"], control_freq=t["control_freq"],
                   sim_freq=t["sim_freq"])
    u = env.unwrapped
    u.reset(seed=args.seed, options={"init_box_xy_yaw": args.init_pose, "goal_box_xy_yaw": args.goal_pose})
    planner = SamplingMPCPlanner(
        model=model, hand_fk=u.hand_fk, num_samples=args.num_samples, horizon=cfg["mpc"]["horizon"],
        num_iters=args.num_iters, cd_weight=cfg["mpc"]["cost_weights"]["cd"],
        emd_weight=cfg["mpc"]["cost_weights"]["emd"], elite_frac=cfg["mpc"]["elite_frac"],
        rollout_chunk_size=args.rollout_chunk_size, clearance=cfg["data_collection"]["z_push_clearance"],
        seed=args.seed)

    goal_np = u.get_goal_particles_np()
    goal_t = torch.tensor(goal_np, device=device)[None]
    canon = u.canonical_box_pts
    links = [n for n in u.hand_fk.link_meshes if n in u._link_map]

    def cost(pts):
        p = torch.tensor(pts, device=device)[None]
        return float(chamfer_distance(p, goal_t)) + float(emd_distance(p, goal_t))

    state = {"pred": u.get_sim_object_particles_np(), "hand": u.get_sim_hand_particles_np()}
    frames = []

    def capture():
        real = u.get_sim_object_particles_np()
        frames.append({
            "links": {n: _flat(u._link_map[n].pose.to_transformation_matrix()[0].cpu().numpy()) for n in links},
            "box": _flat(fit_rigid_pose(canon, state["pred"])),
            "real": _flat(u.box.pose.to_transformation_matrix()[0].cpu().numpy()),
            "hp": np.round(state["hand"], 4).reshape(-1).tolist(),
            "op": np.round(state["pred"], 4).reshape(-1).tolist(),
            "err": float(100 * np.linalg.norm(state["pred"].mean(0) - real.mean(0))),
        })

    orig_step = u.step_actuated_qpos

    def model_step(q):
        h0 = state["hand"]
        h1, real_obj, q_u = orig_step(q)                       # physics (for the outline + the hand pose)
        with torch.no_grad():                                   # world model: where does the box go?
            nxt = model.forward_step(torch.tensor(state["pred"], device=device)[None],
                                     torch.tensor(h0, device=device)[None],
                                     torch.tensor(h1 - h0, device=device)[None])
        state["pred"], state["hand"] = nxt[0].cpu().numpy(), h1
        capture()
        return h1, real_obj, q_u

    u.step_actuated_qpos = model_step
    capture()
    print(f"[{hand}] start: model-believed cost {cost(state['pred']):.3f}, real cost {cost(u.get_sim_object_particles_np()):.3f}")

    for cycle in range(1, args.cycles + 1):
        if args.mode == "mpc":
            state["pred"] = u.get_sim_object_particles_np()     # re-sync with reality before planning
        plan = planner.plan_cycle(state["pred"], u.get_urdf_qpos_np(), goal_np, allow_reposition=True)
        if plan.needs_reposition:
            u.safe_reposition(plan.q_act_traj[0])
        for s in range(cfg["mpc"]["exec_steps"]):
            u.step_actuated_qpos(plan.q_act_traj[s + 1])
        believed, real = cost(state["pred"]), cost(u.get_sim_object_particles_np())
        print(f"[{hand}] cycle {cycle:02d} | model-believed cost {believed:.3f} | real cost {real:.3f} "
              f"| model-vs-real box offset {frames[-1]['err']:.1f} cm")
        if believed < 0.01:
            print(f"[{hand}] the model believes the goal is reached")
            break

    ep = {
        "label": f"{pretty}: {args.mode}",
        "hand": hand, "meshes": hand, "policy": args.mode,
        "notes": (f"Hand motion chosen by world-model MPC. Final distance to goal (CD+EMD): "
                  f"model believes {believed:.3f} m, real physics {real:.3f} m."),
        "box_half": list(u.box_half_size),
        "goal": _flat(u.goal_box.pose.to_transformation_matrix()[0].cpu().numpy()),
        "frames": frames,
    }
    mesh = hand_mesh_payload(u.hand_fk)
    env.close()
    return ep, mesh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/push_box.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--hands", nargs="+", default=["ability_hand", "xhand"])
    ap.add_argument("--mode", nargs="+", default=["imagine", "mpc"], choices=["imagine", "mpc"])
    ap.add_argument("--init-pose", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    ap.add_argument("--goal-pose", nargs=3, type=float, default=[0.08, 0.05, 0.6])
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=500)
    ap.add_argument("--num-iters", type=int, default=10)
    ap.add_argument("--rollout-chunk-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/model_demo_3d.html")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(Path(__file__).resolve().parent / args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = DPINet(WorldModelConfig(**ckpt["world_model_config"])).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    episodes, meshes = [], {}
    for mode in args.mode:
        args_m = argparse.Namespace(**{**vars(args), "mode": mode})
        for hand in args.hands:
            ep, mesh = run_hand(cfg, model, hand, args_m, device)
            episodes.append(ep)
            meshes[hand] = mesh
    out = write_viewer_html(episodes, meshes, Path(args.out), "World model in action")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
