"""Run model-based MPC on one hand and record what the planner imagined, for the film.

Per simulator frame: every link pose, the real box pose and the model's box pose.
Per planning cycle: 40 of the candidate futures the model predicted (final box pose + cost) and the winner.

    python scripts/site/capture_plans.py --hand ability_hand --out outputs/film_ability.json
    python scripts/site/capture_plans.py --hand allegro --out outputs/film_allegro.json
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import envs  # noqa: F401,E402
from embodiments.hand_fk import HAND_SPECS  # noqa: E402
from models.dpi_net import DPINet, WorldModelConfig  # noqa: E402
from models.losses import chamfer_distance, emd_distance  # noqa: E402
from planning.mpc_planner import SamplingMPCPlanner  # noqa: E402
from viz3d import fit_rigid_pose  # noqa: E402


def pose7(T) -> list:
    T = np.asarray(T, float).reshape(4, 4)
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [int(round(v * 1e4)) for v in T[:3, 3]] + [int(round(v * 1e4)) for v in q]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", required=True)
    ap.add_argument("--checkpoint", default="checkpoints/push_box/dpi_net_cotrain_both_best.pt")
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--num-samples", type=int, default=300)
    ap.add_argument("--num-iters", type=int, default=5)
    ap.add_argument("--init-pose", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    ap.add_argument("--goal-pose", nargs=3, type=float, default=[0.08, 0.05, 0.6])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fan", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(REPO / "configs/push_box.yaml"))
    ckpt = torch.load(REPO / args.checkpoint, map_location="cpu", weights_only=False)
    model = DPINet(WorldModelConfig(**ckpt["world_model_config"])).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    t = cfg["task"]
    env = gym.make("DexPushBox-v1", num_envs=1, obs_mode="state_dict", control_mode="pd_joint_pos",
                   render_backend="none", robot_uids=HAND_SPECS[args.hand].uid, box_half_size=t["box_half_size"],
                   box_density=t["box_density"], box_static_friction=t["box_static_friction"],
                   box_dynamic_friction=t["box_dynamic_friction"], num_hand_particles=t["num_hand_particles"],
                   num_object_particles=t["num_object_particles"], control_freq=t["control_freq"], sim_freq=t["sim_freq"])
    u = env.unwrapped
    u.reset(seed=args.seed, options={"init_box_xy_yaw": args.init_pose, "goal_box_xy_yaw": args.goal_pose})
    planner = SamplingMPCPlanner(
        model=model, hand_fk=u.hand_fk, num_samples=args.num_samples, horizon=cfg["mpc"]["horizon"],
        num_iters=args.num_iters, cd_weight=cfg["mpc"]["cost_weights"]["cd"], emd_weight=cfg["mpc"]["cost_weights"]["emd"],
        elite_frac=cfg["mpc"]["elite_frac"], rollout_chunk_size=args.num_samples,
        clearance=cfg["data_collection"]["z_push_clearance"], seed=args.seed)

    captured = {}
    original = planner._rollout_and_score

    def recording(curr, q_trajs, goal):
        res = original(curr, q_trajs, goal)
        if "final" not in captured:          # the first, widest search of the cycle
            captured["final"] = res[3].cpu().numpy()
            captured["cost"] = res[0].cpu().numpy()
        return res

    planner._rollout_and_score = recording

    goal_np = u.get_goal_particles_np()
    goal_t = torch.tensor(goal_np)[None]
    canon = u.canonical_box_pts
    links = [n for n in u.hand_fk.link_meshes if n in u._link_map]
    state = {"pred": u.get_sim_object_particles_np(), "hand": u.get_sim_hand_particles_np()}
    frames = []

    def cost(pts):
        p = torch.tensor(pts)[None]
        return float(chamfer_distance(p, goal_t)) + float(emd_distance(p, goal_t))

    def capture():
        frames.append({
            "links": [pose7(u._link_map[n].pose.to_transformation_matrix()[0].cpu().numpy()) for n in links],
            "box": pose7(u.box.pose.to_transformation_matrix()[0].cpu().numpy()),
            "pred": pose7(fit_rigid_pose(canon, state["pred"])),
        })

    step = u.step_actuated_qpos

    def model_step(q):
        h0 = state["hand"]
        h1, real_obj, q_u = step(q)
        with torch.no_grad():
            nxt = model.forward_step(torch.tensor(state["pred"])[None], torch.tensor(h0)[None], torch.tensor(h1 - h0)[None])
        state["pred"], state["hand"] = nxt[0].numpy(), h1
        capture()
        return h1, real_obj, q_u

    u.step_actuated_qpos = model_step
    capture()
    rng = np.random.default_rng(1)
    cycles = []
    real = cost(u.get_sim_object_particles_np())
    print(f"[{args.hand}] start: real cost {real:.3f}")
    for c in range(1, args.cycles + 1):
        state["pred"] = u.get_sim_object_particles_np()          # observe the real box, then plan
        captured.clear()
        plan = planner.plan_cycle(state["pred"], u.get_urdf_qpos_np(), goal_np, allow_reposition=True)
        n = len(captured["final"])
        pick = rng.choice(n, size=min(args.fan, n), replace=False)
        start = len(frames) - 1
        if plan.needs_reposition:
            u.safe_reposition(plan.q_act_traj[0])
        for s in range(cfg["mpc"]["exec_steps"]):
            u.step_actuated_qpos(plan.q_act_traj[s + 1])
        real = cost(u.get_sim_object_particles_np())
        box = u.box.pose.to_transformation_matrix()[0].cpu().numpy()
        cycles.append({
            "start": start, "end": len(frames) - 1,
            "cands": [pose7(fit_rigid_pose(canon, captured["final"][i])) for i in pick],
            "costs": [round(float(captured["cost"][i]), 4) for i in pick],
            "best": pose7(fit_rigid_pose(canon, plan.pred_final_obj)), "best_cost": round(plan.best_cost, 4),
            "real_cost": round(real, 4),
        })
        print(f"[{args.hand}] cycle {c}: frames {start}-{len(frames) - 1}, predicted {plan.best_cost:.3f}, real {real:.3f}, "
              f"box at ({box[0, 3]:+.3f}, {box[1, 3]:+.3f}, {box[2, 3]:+.3f})")

    out = {"hand": args.hand, "links": links, "frames": frames, "cycles": cycles,
           "goal": pose7(u.goal_box.pose.to_transformation_matrix()[0].cpu().numpy()), "half": list(u.box_half_size)}
    env.close()
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
