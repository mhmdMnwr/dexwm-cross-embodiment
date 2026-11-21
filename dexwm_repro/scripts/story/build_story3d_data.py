"""Collect everything the 3D presentation needs into outputs/story3d_data.json.

* real hand meshes from the URDFs (simplified, quantized to uint16, packed as base64)
* finger motion computed with the hands' exact forward kinematics (idle wave, finger-by-finger count)
* a recorded training-style push per hand (outputs/hands_3d.html, from view_hands.py)
* a never-seen push per hand with the model's open-loop prediction (data/fresh_unseen, seed 777)
* the model-planned MPC run per hand (outputs/model_demo_3d.html, from model_demo.py)
* the numbers shown in the text (outputs/story_data.json, from build_story_data.py)

    python scripts/story/build_story3d_data.py
"""

import base64
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from embodiments.hand_fk import HandFK  # noqa: E402
from envs.dex_push_box import sample_canonical_box_particles  # noqa: E402
from models.dpi_net import DPINet, WorldModelConfig  # noqa: E402
from planning.primitives import FINGER_POSTURES  # noqa: E402
from viz3d import cluster_decimate, fit_rigid_pose  # noqa: E402

HANDS = ["ability_hand", "xhand"]
CELL = {"ability_hand": 0.0006, "xhand": 0.0008}           # voxel size for mesh simplification
BASE = {"ability_hand": "base", "xhand": "right_hand_link"}
TIPS = {"ability_hand": ["index_L2", "middle_L2", "ring_L2", "pinky_L2"],
        "xhand": ["right_hand_index_rota_tip", "right_hand_mid_tip", "right_hand_ring_tip", "right_hand_pinky_tip"]}
THUMB = {"ability_hand": "thumb_L2", "xhand": "right_hand_thumb_rota_tip"}
HALF = np.array([0.06, 0.04, 0.025])
CANON = sample_canonical_box_particles(tuple(HALF), 100)
LANE_X = {"ability_hand": (-0.39, 0.33), "xhand": (-0.33, 0.39)}  # local x range per lane (lanes at x = -/+0.36)


def pose7(T) -> list:
    """4x4 -> [x, y, z] in 0.1 mm + quaternion [x, y, z, w] * 1e4 (ints keep the JSON small)."""
    T = np.asarray(T, float).reshape(4, 4)
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [int(round(v * 1e4)) for v in T[:3, 3]] + [int(round(v * 1e4)) for v in q]


def mm(a) -> list:
    return np.rint(np.asarray(a) * 1000).astype(int).reshape(-1).tolist()


def fk_links(fk: HandFK, q_urdf: np.ndarray) -> dict:
    q = torch.tensor(np.asarray(q_urdf, np.float32))[None]
    tf = fk.chain.forward_kinematics(q[:, fk._urdf_to_chain_idx])
    return {n: tf[n].get_matrix()[0].numpy().astype(np.float64) for n in fk.link_meshes}


def finger_q(hand: str, curl: np.ndarray) -> np.ndarray:
    """Per-finger curl in [0, 1] (0 = extended, 1 = curled) -> actuated finger joint vector."""
    groups = FINGER_POSTURES[hand].finger_groups
    n = max(i for g in groups for i, _, _ in g) + 1
    out = np.zeros(n, np.float32)
    for f, g in enumerate(groups):
        for j, ext, cur in g:
            out[j] = ext + (cur - ext) * curl[f]
    return out


def urdf_from_fingers(fk: HandFK, q_f: np.ndarray) -> np.ndarray:
    q_act = torch.tensor(np.concatenate([np.zeros(6, np.float32), q_f]))
    return fk.actuated_to_urdf_qpos(q_act[None])[0].numpy()


def actuated_joint_links(fk: HandFK) -> list:
    """Child link of every actuated finger joint: where the joint sits on the hand."""
    root = ET.parse(fk.urdf_path).getroot()
    child = {j.attrib["name"]: j.find("child").attrib["link"] for j in root.findall("joint")}
    return [child[j] for j in fk.spec.actuated_finger_joints]


def hero_frame(fk: HandFK, hand: str) -> np.ndarray:
    """Rigid transform that stands the open hand upright: fingers +z, palm toward -y, centred at 0."""
    L = fk_links(fk, urdf_from_fingers(fk, finger_q(hand, np.zeros(5))))
    o = L[BASE[hand]][:3, 3]
    tips = np.mean([L[n][:3, 3] for n in TIPS[hand]], axis=0)
    d = tips - o
    d /= np.linalg.norm(d)
    t = L[THUMB[hand]][:3, 3] - o
    n = np.cross(d, t)
    n /= np.linalg.norm(n)
    sy = -n
    sx = np.cross(sy, d)
    R = np.stack([sx, sy, d])            # rows = source axes -> world x, y, z
    pts = []
    for name, items in fk.link_meshes.items():
        for m, _ in items:
            v = np.asarray(m.vertices)
            pts.append(v[:: max(1, len(v) // 400)] @ L[name][:3, :3].T + L[name][:3, 3])
    pts = np.concatenate(pts) @ R.T
    c = (pts.min(0) + pts.max(0)) / 2
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -c
    return T


def posture_sequence(fk: HandFK, hand: str, T: np.ndarray, curls: np.ndarray) -> dict:
    return {"links": [[pose7(T @ L[n]) for n in fk.link_meshes]
                      for L in (fk_links(fk, urdf_from_fingers(fk, finger_q(hand, c))) for c in curls)]}


def particle_attachment(fk: HandFK) -> list:
    """[link index, x, y, z in 1e-5 m] for each of the hand's particles, in FK order."""
    names = list(fk.link_meshes)
    out = []
    for ln in fk.particle_link_names:
        for p in fk.local_points_by_link[ln].cpu().numpy():
            out.append([names.index(ln)] + [int(round(v * 1e5)) for v in p])
    return out


def mesh_blob(fk: HandFK, hand: str, blob: bytearray) -> dict:
    out = {}
    for name, items in fk.link_meshes.items():
        m = trimesh.util.concatenate([a for a, _ in items]) if len(items) > 1 else items[0][0].copy()
        m.merge_vertices()
        v, f = cluster_decimate(np.asarray(m.vertices), np.asarray(m.faces), CELL[hand])
        if len(f) == 0:
            continue
        lo = v.min(0)
        sc = float(max((v.max(0) - lo).max(), 1e-6) / 65535)
        qv = np.round((v - lo) / sc).astype(np.uint16)
        big = len(v) >= 65536
        while len(blob) % 4:
            blob.append(0)
        ov = len(blob)
        blob += qv.tobytes()
        while len(blob) % 4:
            blob.append(0)
        of = len(blob)
        blob += f.astype(np.uint32 if big else np.uint16).tobytes()
        out[name] = {"lo": np.round(lo, 7).tolist(), "sc": sc, "nv": int(len(v)), "nf": int(len(f)),
                     "ov": ov, "of": of, "u32": big}
    return out


def read_viewer(path: Path) -> dict:
    html = path.read_text()
    data, _ = json.JSONDecoder().raw_decode(html[html.index('{"episodes":'):])
    return data


def lane_fit(xy: np.ndarray, hand: str) -> bool:
    lo, hi = LANE_X[hand]
    return bool(xy[:, 0].min() > lo and xy[:, 0].max() < hi and np.abs(xy[:, 1]).max() < 0.36)


def contact_frame(box_xy: np.ndarray) -> int:
    """First frame at which the box starts to move (the hand touches it)."""
    step = np.linalg.norm(np.diff(box_xy, axis=0), axis=1)
    hits = np.nonzero(step > 0.0015)[0]
    return int(hits[0]) if len(hits) else 0


def main() -> None:
    out = {"hands": {}, "half": HALF.tolist(), "canon": [int(round(v * 1e5)) for v in CANON.reshape(-1)]}
    blob = bytearray()

    for hand in HANDS:
        fk = HandFK(hand)
        T = hero_frame(fk, hand)
        n_f = len(FINGER_POSTURES[hand].finger_groups)
        # idle: a slow wave through the fingers (loops)
        k = np.arange(72) / 72
        idle = np.stack([0.42 * (0.5 - 0.5 * np.cos(2 * np.pi * (k - 0.13 * f))) for f in range(n_f)], 1)
        # count: fingers close one after another, then open one after another
        s = np.linspace(0, 1, 61)
        count = []
        for x in s:
            c = np.zeros(n_f)
            for f in range(n_f):
                close = np.clip((x - 0.08 * f) / 0.16, 0, 1)
                open_ = np.clip((x - 0.5 - 0.08 * f) / 0.16, 0, 1)
                c[f] = 0.5 - 0.5 * np.cos(np.pi * (close - open_))
            count.append(c)
        out["hands"][hand] = {
            "links": list(fk.link_meshes),
            "base": BASE[hand],
            "joints": [list(fk.link_meshes).index(n) for n in actuated_joint_links(fk)],
            "attach": particle_attachment(fk),
            "dof": len(fk.spec.actuated_finger_joints),
            "idle": posture_sequence(fk, hand, T, idle),
            "count": posture_sequence(fk, hand, T, np.array(count)),
            "mesh": mesh_blob(fk, hand, blob),
        }

    # training-style pushes (real physics, recorded by view_hands.py)
    train = read_viewer(REPO / "outputs/hands_3d.html")
    demo = read_viewer(REPO / "outputs/model_demo_3d.html")
    ckpt = torch.load(REPO / "checkpoints/push_box/dpi_net_cotrain_both_best.pt", map_location="cpu", weights_only=False)
    model = DPINet(WorldModelConfig(**ckpt["world_model_config"])).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    for hand in HANDS:
        H = out["hands"][hand]
        names = H["links"]
        # 1. training-style pushes that stay in the hand's lane, biggest mover first
        pushes = []
        for ep in (e for e in train["episodes"] if e["hand"] == hand):
            fr = ep["frames"]
            box_xy = np.array([np.asarray(f["box"]).reshape(4, 4)[:2, 3] for f in fr])
            hp_xy = np.concatenate([np.asarray(f["hp"]).reshape(-1, 3)[:, :2] for f in fr])
            moved = float(np.linalg.norm(box_xy[-1] - box_xy[0]))
            if lane_fit(np.concatenate([box_xy, hp_xy]), hand):
                pushes.append((moved, ep, contact_frame(box_xy)))
        pushes.sort(key=lambda t: -t[0])
        H["train"] = []
        for moved, ep, c in pushes:
            fr = ep["frames"]
            print(f"[{hand}] training push: {ep['label']}, box moved {100 * moved:.1f} cm, contact at frame {c}/{len(fr)}")
            H["train"].append({
                "links": [[pose7(f["links"][n]) for n in names] for f in fr],
                "box": [pose7(f["box"]) for f in fr],
                "contact": c,
                "moved": round(100 * moved, 1),
            })

        # 2. never-seen pushes: exact hand pose from recorded joints, model rolled out open loop
        fk = HandFK(hand)
        cands = []
        with h5py.File(REPO / f"data/fresh_unseen/{hand}_push_box.h5") as f:
            for key in sorted(f.keys()):
                obj, hp, qp = f[key]["obj_particles"][()], f[key]["hand_particles"][()], f[key]["qpos"][()]
                pred = [obj[0]]
                with torch.no_grad():
                    for t in range(len(hp) - 1):
                        nxt = model.forward_step(torch.tensor(pred[-1])[None], torch.tensor(hp[t])[None],
                                                 torch.tensor(hp[t + 1] - hp[t])[None])
                        pred.append(nxt[0].numpy())
                pred = np.stack(pred)
                moved = float(np.linalg.norm(obj[-1].mean(0) - obj[0].mean(0)))
                xy = np.concatenate([obj[..., :2].reshape(-1, 2), pred[..., :2].reshape(-1, 2), hp[..., :2].reshape(-1, 2)])
                cands.append((moved, key, obj, hp, qp, pred, lane_fit(xy, hand)))
        ok = [c for c in cands if c[6] and 0.08 < c[0]] or [c for c in cands if c[6]] or cands
        moved, key, obj, hp, qp, pred, _ = sorted(ok, key=lambda c: c[0])[len(ok) // 2]  # the median mover
        fk_err = max(float(np.abs(fk.forward_urdf(torch.tensor(qp[t])).numpy() - hp[t]).max()) for t in (0, len(qp) - 1))
        gap = [float(np.linalg.norm(p.mean(0) - o.mean(0))) for p, o in zip(pred, obj)]
        print(f"[{hand}] unseen push {key}: box moved {100 * moved:.1f} cm, final model gap {100 * gap[-1]:.1f} cm, "
              f"FK check {1000 * fk_err:.2f} mm")
        H["fresh"] = {
            "links": [[pose7(L[n]) for n in names] for L in (fk_links(fk, q) for q in qp)],
            "box": [pose7(fit_rigid_pose(CANON, o)) for o in obj],
            "pred": [pose7(fit_rigid_pose(CANON, p)) for p in pred],
            "gap": [round(100 * g, 1) for g in gap],
            "moved": round(100 * moved, 1),
        }

        # 3. model-planned run (MPC re-synced to physics every 2 steps)
        ep = next(e for e in demo["episodes"] if e["hand"] == hand and e["policy"] == "mpc")
        fr = ep["frames"]
        H["mpc"] = {
            "links": [[pose7(f["links"][n]) for n in names] for f in fr],
            "box": [pose7(f["real"]) for f in fr],
            "pred": [pose7(f["box"]) for f in fr],
            "gap": [round(f["err"], 1) for f in fr],
            "goal": pose7(ep["goal"]),
        }
        print(f"[{hand}] mpc run: {len(fr)} frames")

    out["numbers"] = json.loads((REPO / "outputs/story_data.json").read_text())
    for k in ("episodes", "fresh"):
        out["numbers"].pop(k, None)
    story = json.loads((REPO / "outputs/story_data.json").read_text())
    out["numbers"]["fresh"] = {h: {k: v for k, v in story["fresh"][h].items() if k != "track"} for h in HANDS}
    out["mesh_b64"] = base64.b64encode(bytes(blob)).decode()

    p = REPO / "outputs/story3d_data.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    print(f"mesh blob {len(blob) / 1e3:.0f} kB, wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
