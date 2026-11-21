"""Assets for the film: the two training hands (Ability Hand, XHand), the unseen Allegro Hand, and recorded runs.

Writes into the Next.js project (--site):
    public/film/ability.glb, xhand.glb      full-detail meshes, one node per link (link frame)
    public/film/film.json                   kinematic trees, finger synergies, the 50 training points,
                                            surface dust for the dissolve, training pushes, planner runs

    python -I scripts/site/build_film_data.py --site ../dexwm-site
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "site"))

from build_site_data import frame_from  # noqa: E402
from embodiments.hand_fk import HAND_SPECS, ROOT_JOINT_NAMES, HandFK  # noqa: E402
from planning.primitives import FINGER_POSTURES  # noqa: E402
from viz3d import cluster_decimate  # noqa: E402

HANDS = ["ability_hand", "xhand"]
CELL = {"ability_hand": 0.0, "xhand": 0.00045}       # 0 = keep the original mesh
TIPS = {"allegro": ["ff_tip", "mf_tip", "rf_tip"], "ability_hand": ["index_L2", "middle_L2", "ring_L2", "pinky_L2"],
        "xhand": ["right_hand_index_rota_tip", "right_hand_mid_tip", "right_hand_ring_tip", "right_hand_pinky_tip"]}
THUMB = {"allegro": "th_tip", "ability_hand": "thumb_L2", "xhand": "right_hand_thumb_rota_tip"}
PALM = {"allegro": "palm", "ability_hand": "thumb_base", "xhand": "right_hand_link"}


def material(hand, link):
    if hand == "ability_hand":
        return "rubber" if link.endswith("_L2") else ("dark" if link in ("base",) else "shell")
    return "rubber" if link.endswith("_tip") else ("dark" if "ee_link" in link else "shell")


def urdf_tree(fk: HandFK, hand: str):
    """Bodies below the floating base, parents first, with joint origins (MuJoCo-style w,x,y,z quats)."""
    root = ET.parse(fk.urdf_path).getroot()
    joints = {j.find("child").attrib["link"]: j for j in root.findall("joint")}
    mount = joints_by_name = {j.attrib["name"]: j for j in root.findall("joint")}
    mount = joints_by_name[ROOT_JOINT_NAMES[-1]].find("child").attrib["link"]
    children = {}
    for j in root.findall("joint"):
        children.setdefault(j.find("parent").attrib["link"], []).append(j.find("child").attrib["link"])

    # finger synergy: joint angle = q0 + k * curl[finger]; finger 0 index .. 3 little, 4 thumb
    groups = FINGER_POSTURES[hand].finger_groups
    act = list(HAND_SPECS[hand].actuated_finger_joints)
    syn = {}
    for g, grp in enumerate(groups):
        finger = 4 if g == 0 else g - 1
        for idx, ext, cur in grp:
            syn[act[idx]] = (finger, ext, cur - ext)
    for child, (parent, mult, off) in HAND_SPECS[hand].mimic_coupling.items():
        f, q0, k = syn[parent]
        syn[child] = (f, q0 * mult + off, k * mult)

    bodies, index = [], {}

    def add(link, parent):
        j = joints.get(link)
        pos, quat = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
        if j is not None and parent >= 0:
            o = j.find("origin")
            if o is not None:
                pos = [float(v) for v in o.attrib.get("xyz", "0 0 0").split()]
                q = Rot.from_euler("xyz", [float(v) for v in o.attrib.get("rpy", "0 0 0").split()]).as_quat()
                quat = [q[3], q[0], q[1], q[2]]
        b = {"name": link, "parent": parent, "pos": pos, "quat": quat, "geoms": []}
        if link in fk.link_meshes:
            b["geoms"].append({"mesh": link, "pos": [0, 0, 0], "quat": [1, 0, 0, 0], "mat": material(hand, link)})
        if j is not None and j.attrib["type"] == "revolute" and parent >= 0:
            lim = j.find("limit")
            f, q0, k = syn.get(j.attrib["name"], (-1, 0.0, 0.0))
            b["joint"] = {"name": j.attrib["name"], "axis": [float(v) for v in j.find("axis").attrib["xyz"].split()],
                          "range": [float(lim.attrib["lower"]), float(lim.attrib["upper"])], "finger": f, "q0": q0, "k": k}
        index[link] = len(bodies)
        bodies.append(b)
        for c in children.get(link, []):
            add(c, index[link])

    add(mount, -1)
    return bodies, index


def export_glb(fk: HandFK, hand: str, out: Path):
    scene = trimesh.Scene()
    tris = 0
    for link, items in fk.link_meshes.items():
        m = trimesh.util.concatenate([a for a, _ in items]) if len(items) > 1 else items[0][0].copy()
        m.merge_vertices()
        if CELL[hand] > 0:
            v, f = cluster_decimate(np.asarray(m.vertices), np.asarray(m.faces), CELL[hand])
            m = trimesh.Trimesh(v, f, process=True)
        tris += len(m.faces)
        scene.add_geometry(trimesh.graph.smooth_shade(m, angle=np.radians(32)), node_name=link, geom_name=link)
    data = scene.export(file_type="glb", include_normals=True)
    out.write_bytes(data)
    print(f"[{hand}] {tris} triangles, {len(data) / 1e6:.2f} MB")


def open_fk(fk: HandFK, hand: str):
    """Link transforms in the mount frame, fingers open, floating base at zero."""
    groups = FINGER_POSTURES[hand].finger_groups
    nf = len(HAND_SPECS[hand].actuated_finger_joints)
    qf = np.zeros(nf, np.float32)
    for g in groups:
        for j, ext, _ in g:
            qf[j] = ext
    q = fk.actuated_to_urdf_qpos(torch.tensor(np.concatenate([np.zeros(6, np.float32), qf]))[None])[0]
    tf = fk.chain.forward_kinematics(q[None, fk._urdf_to_chain_idx])
    return {n: tf[n].get_matrix()[0].numpy().astype(float) for n in tf.keys()}


def hand_assets(hand: str, site: Path, bodies=None):
    fk = HandFK(hand)
    if bodies is None:
        bodies, index = urdf_tree(fk, hand)
        export_glb(fk, hand, site / "public" / "film" / f"{'ability' if hand == 'ability_hand' else 'xhand'}.glb")
    else:
        index = {b["name"]: i for i, b in enumerate(bodies)}
    M = open_fk(fk, hand)

    def centroid(link):
        v = np.concatenate([np.asarray(m.vertices) for m, _ in fk.link_meshes[link]])
        return (v @ M[link][:3, :3].T + M[link][:3, 3]).mean(0)

    palm, tips, thumb = centroid(PALM[hand]), np.mean([centroid(t) for t in TIPS[hand]], 0), centroid(THUMB[hand])
    F, length = frame_from(palm, tips, thumb)
    # express palm + frame in the coordinates the film poses the tree in (its root body's parent frame);
    # for the Allegro the Menagerie root differs from the URDF mount by a fixed rotation
    b0 = bodies[0]
    w, x, y, z = b0["quat"]
    L0 = np.eye(4)
    L0[:3, :3] = Rot.from_quat([x, y, z, w]).as_matrix()
    L0[:3, 3] = b0["pos"]
    C = L0 @ np.linalg.inv(M[b0["name"]])
    palm = C[:3, :3] @ palm + C[:3, 3]
    F = C[:3, :3] @ F

    # the 50 points the model was trained on, attached to their links
    points = []
    for link in fk.particle_link_names:
        for p in fk.local_points_by_link[link].numpy():
            points.append([index[link]] + [round(float(v), 5) for v in p])

    # dense surface dust for the dissolve: each grain is pulled to its nearest training point
    rng = np.random.default_rng(3)
    areas = {l: sum(m.area for m, _ in it) for l, it in fk.link_meshes.items()}
    total = sum(areas.values())
    dust = []
    world_pts = np.array([M[fk.particle_link_names[0]][:3, :3] @ np.zeros(3)])  # placeholder
    train_world = np.array([(M[bodies[p[0]]["name"]][:3, :3] @ np.array(p[1:]) + M[bodies[p[0]]["name"]][:3, 3]) for p in points])
    for link, items in fk.link_meshes.items():
        m = trimesh.util.concatenate([a for a, _ in items]) if len(items) > 1 else items[0][0]
        n = max(12, int(1800 * areas[link] / total))
        p, _ = trimesh.sample.sample_surface(m, n, seed=int(rng.integers(1 << 30)))
        w = p @ M[link][:3, :3].T + M[link][:3, 3]
        near = np.argmin(((w[:, None, :] - train_world[None]) ** 2).sum(-1), 1)
        for q, k in zip(p, near):
            dust.append([index[link], round(float(q[0]), 5), round(float(q[1]), 5), round(float(q[2]), 5), int(k)])
    del world_pts
    return {
        "bodies": bodies, "points": points, "dust": dust,
        "palm": np.round(palm, 5).tolist(), "frame": np.round(F, 5).tolist(), "length": round(float(length), 4),
        "dof": len(HAND_SPECS[hand].actuated_finger_joints),
    }


def training_pushes(hand: str, n: int = 3):
    """The most compact pushes in which the box clearly moves (5 cm+): they read best on screen."""
    out = []
    with h5py.File(REPO / f"data/push_box/{hand}_push_box.h5") as f:
        cands = []
        for k in f.keys():
            hp, op = f[k]["hand_particles"][()], f[k]["obj_particles"][()]
            c0, c1 = op[0].mean(0), op[-1].mean(0)
            mid = (c0 + c1) / 2
            disp = float(np.linalg.norm((c1 - c0)[:2]))
            reach = float(np.abs(np.concatenate([hp.reshape(-1, 3), op.reshape(-1, 3)])[:, :2] - mid[:2]).max())
            if disp >= 0.05:
                cands.append((reach, k, disp))
        cands.sort()
        keys = [k for _, k, _ in cands[:n]]
        print(f"[{hand}] most compact pushes with a 5 cm+ box motion:", [(k, round(r, 3), round(d, 3)) for r, k, d in cands[:n]])
        for k in keys[:n]:
            hp, op = f[k]["hand_particles"][()], f[k]["obj_particles"][()]
            out.append({"hand": np.rint(hp * 1000).astype(int).reshape(len(hp), -1).tolist(),
                        "box": np.rint(op * 1000).astype(int).reshape(len(op), -1).tolist()})
    return out


def allegro_assets(site: Path):
    """The unseen hand: MuJoCo Menagerie tree (its meshes are public/models/allegro.glb) + its own 50 points."""
    story = json.loads((site / "data" / "story.json").read_text())
    return hand_assets("allegro", site, bodies=story["hands"]["allegro"]["bodies"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, type=Path)
    args = ap.parse_args()
    (args.site / "public" / "film").mkdir(parents=True, exist_ok=True)
    story = json.loads((args.site / "data" / "story.json").read_text())
    out = {
        "hands": {"ability": hand_assets("ability_hand", args.site), "xhand": hand_assets("xhand", args.site)},
        "allegro": allegro_assets(args.site),
        "canon": story["canon"], "half": story["half"],
        "loss": story["numbers"]["history"]["val"],
        "train": {"ability": training_pushes("ability_hand"), "xhand": training_pushes("xhand")},
        "runs": {"ability": json.loads((REPO / "outputs/film_ability.json").read_text()),
                 "allegro": json.loads((REPO / "outputs/film_allegro.json").read_text())},
    }
    p = args.site / "public" / "film" / "film.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
