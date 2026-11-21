"""Collect every real number + particle track the presentation needs into outputs/story_data.json.

Inputs: the trained checkpoint, its history, outputs/model_demo_3d.html + outputs/model_demo_log.txt
(from model_demo.py) and data/fresh_unseen/*.h5 (collect_push_box.py --seed 777, never used in training).
    python scripts/story/build_story_data.py
"""
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from envs.dex_push_box import sample_canonical_box_particles  # noqa: E402
from models.dpi_net import DPINet, WorldModelConfig  # noqa: E402
from viz3d import fit_rigid_pose  # noqa: E402

HALF = np.array([0.06, 0.04, 0.025])
CANON = sample_canonical_box_particles(tuple(HALF), 100)
SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def mm(a):
    return np.rint(np.asarray(a) * 1000).astype(int).reshape(-1).tolist()


def corners(T):
    T = np.asarray(T, float).reshape(4, 4)
    c = (SIGNS * HALF) @ T[:3, :3].T + T[:3, 3]
    return mm(c)


out = {}

# 1. training history
h = json.loads((REPO / "checkpoints/push_box/history_cotrain_both.json").read_text())
hist = h["history"]
out["history"] = {
    "epoch": [r["epoch"] for r in hist],
    "train": [float(f"{r['train_loss']:.3g}") for r in hist],
    "val": [float(f"{r['val_mse']:.3g}") for r in hist],
    "static": float(f"{hist[0]['val_static_mse']:.3g}"),
    "best_epoch": min(hist, key=lambda r: r["val_loss"])["epoch"],
}
out["perHand"] = {k: {"mse": float(f"{v['mse']:.3g}"), "static": float(f"{v['static_mse']:.3g}"),
                      "ratio": round(v["static_mse"] / v["mse"], 1)} for k, v in h["per_hand_eval"].items()}

# 2. closed-loop cycles from the model_demo log
log = (REPO / "outputs/model_demo_log.txt").read_text()
runs, cur = [], None
for line in log.splitlines():
    m = re.match(r"\[(\w+)\] start: model-believed cost ([\d.]+), real cost ([\d.]+)", line)
    if m:
        cur = {"hand": m[1], "believed": [float(m[2])], "real": [float(m[3])], "offset": [0.0]}
        runs.append(cur)
        continue
    m = re.match(r"\[(\w+)\] cycle \d+ \| model-believed cost ([\d.]+) \| real cost ([\d.]+) \| model-vs-real box offset ([\d.]+) cm", line)
    if m:
        cur["believed"].append(float(m[2])); cur["real"].append(float(m[3])); cur["offset"].append(float(m[4]))
for i, r in enumerate(runs):
    r["mode"] = "imagine" if i < 2 else "mpc"
out["closedLoop"] = runs

# 3. model_demo episodes (real model output + real physics)
html = (REPO / "outputs/model_demo_3d.html").read_text()
start = html.index('{"episodes":')
data, _ = json.JSONDecoder().raw_decode(html[start:])
eps = []
for ep in data["episodes"]:
    fr = ep["frames"]
    eps.append({
        "hand": ep["hand"], "mode": ep["policy"],
        "goal": corners(ep["goal"]),
        "hp": [mm(f["hp"]) for f in fr],
        "op": [mm(f["op"]) for f in fr],
        "pc": [corners(f["box"]) for f in fr],
        "rc": [corners(f["real"]) for f in fr],
        "err": [round(f["err"], 1) for f in fr],
    })
out["episodes"] = eps

# 4. fresh (never seen) pushes: model open-loop rollout vs physics
ckpt = torch.load(REPO / "checkpoints/push_box/dpi_net_cotrain_both_best.pt", map_location="cpu", weights_only=False)
model = DPINet(WorldModelConfig(**ckpt["world_model_config"])).eval()
model.load_state_dict(ckpt["model_state_dict"])
fresh = {}
for hand in ("ability_hand", "xhand"):
    stats, tracks = [], []
    with h5py.File(REPO / f"data/fresh_unseen/{hand}_push_box.h5") as f:
        for key in sorted(f.keys()):
            obj = f[key]["obj_particles"][()]
            hp = f[key]["hand_particles"][()]
            pred = [obj[0]]
            with torch.no_grad():
                for t in range(len(hp) - 1):
                    nxt = model.forward_step(torch.tensor(pred[-1])[None], torch.tensor(hp[t])[None],
                                             torch.tensor(hp[t + 1] - hp[t])[None])
                    pred.append(nxt[0].numpy())
            pred = np.stack(pred)
            moved = np.linalg.norm(obj[-1].mean(0) - obj[0].mean(0))
            err = np.linalg.norm(pred[-1].mean(0) - obj[-1].mean(0))
            err5 = np.linalg.norm(pred[5].mean(0) - obj[5].mean(0))
            static5 = np.linalg.norm(obj[5].mean(0) - obj[0].mean(0))
            stats.append((moved, err, err5, static5))
            tracks.append((moved, obj, hp, pred))
    st = np.array(stats)
    moved, obj, hp, pred = max(tracks, key=lambda t: t[0])  # the push that moves the box the most
    fresh[hand] = {
        "n": len(stats),
        "moved_cm": round(100 * float(st[:, 0].mean()), 1),
        "err_cm": round(100 * float(st[:, 1].mean()), 1),
        "err5_cm": round(100 * float(st[:, 2].mean()), 2),
        "static5_cm": round(100 * float(st[:, 3].mean()), 2),
        "track": {
            "moved_cm": round(100 * float(moved), 1),
            "err_cm": round(100 * float(np.linalg.norm(pred[-1].mean(0) - obj[-1].mean(0))), 1),
            "hp": [mm(x) for x in hp],
            "op": [mm(x) for x in pred],
            "ro": [mm(x) for x in obj],
            "pc": [corners(fit_rigid_pose(CANON, x)) for x in pred],
            "rc": [corners(fit_rigid_pose(CANON, x)) for x in obj],
            "err": [round(100 * float(np.linalg.norm(p.mean(0) - o.mean(0))), 1) for p, o in zip(pred, obj)],
        },
    }
out["fresh"] = fresh

p = REPO / "outputs/story_data.json"
p.write_text(json.dumps(out, separators=(",", ":")))
print(f"wrote {p} {p.stat().st_size / 1e3:.0f} kB")
print("frames per episode:", [len(e["hp"]) for e in eps])
for k, v in fresh.items():
    print(k, {kk: vv for kk, vv in v.items() if kk != "track"}, "track moved", v["track"]["moved_cm"], "err", v["track"]["err_cm"])
print("closed loop runs:", [(r["hand"], r["mode"], r["real"][0], r["real"][-1]) for r in runs])
print("history best", out["history"]["best_epoch"], out["perHand"])
