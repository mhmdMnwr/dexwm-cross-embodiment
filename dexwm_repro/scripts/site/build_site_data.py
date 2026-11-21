"""Turn MuJoCo Menagerie hands into web assets and map the recorded DexWM runs onto them.

The experiments used the Ability Hand and the XHand. The website shows the Allegro Hand and the Shadow
Hand instead (MuJoCo Menagerie, BSD / Apache-2.0). For every recorded frame we keep the real palm pose
and the real finger closure of the original hand and pose the stand-in hand the same way:

    Ability Hand  ->  Allegro Hand   (index, middle, ring, thumb; the pinky has no counterpart)
    XHand         ->  Shadow Hand    (all five fingers)

Writes into the Next.js project (--site):
    public/models/allegro.glb, shadow.glb   one node per visual mesh, crease-aware normals
    data/story.json                          kinematic trees, hand points, mapped motion, boxes, numbers

    python -I scripts/site/build_site_data.py --menagerie ../dexwm-site/vendor/menagerie --site ../dexwm-site
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from embodiments.hand_fk import HandFK, farthest_point_sampling_np  # noqa: E402
from planning.primitives import FINGER_POSTURES  # noqa: E402

ORIG = {"allegro": "ability_hand", "shadow": "xhand"}           # stand-in -> hand used in the experiments
ORIG_TIPS = {"ability_hand": ["index_L2", "middle_L2", "ring_L2", "pinky_L2", "thumb_L2"],
             "xhand": ["right_hand_index_rota_tip", "right_hand_mid_tip", "right_hand_ring_tip",
                       "right_hand_pinky_tip", "right_hand_thumb_rota_tip"]}
ORIG_PALM = {"ability_hand": "base", "xhand": "right_hand_link"}

# finger index: 0 index, 1 middle, 2 ring, 3 little, 4 thumb; joint angle = q0 + k * curl[finger]
SYNERGY = {
    "shadow": {
        "rh_FFJ3": (0, 0.05, 1.35), "rh_FFJ2": (0, 0.05, 1.2), "rh_FFJ1": (0, 0.02, 1.0),
        "rh_MFJ3": (1, 0.05, 1.35), "rh_MFJ2": (1, 0.05, 1.2), "rh_MFJ1": (1, 0.02, 1.0),
        "rh_RFJ3": (2, 0.05, 1.35), "rh_RFJ2": (2, 0.05, 1.2), "rh_RFJ1": (2, 0.02, 1.0),
        "rh_LFJ5": (3, 0.0, 0.35), "rh_LFJ3": (3, 0.05, 1.35), "rh_LFJ2": (3, 0.05, 1.2), "rh_LFJ1": (3, 0.02, 1.0),
        "rh_THJ5": (4, 0.3, 0.45), "rh_THJ4": (4, 0.35, 0.85), "rh_THJ2": (4, 0.0, 0.35), "rh_THJ1": (4, 0.1, 1.0),
    },
    "allegro": {
        "ffj1": (0, 0.05, 1.3), "ffj2": (0, 0.05, 1.3), "ffj3": (0, 0.05, 1.1),
        "mfj1": (1, 0.05, 1.3), "mfj2": (1, 0.05, 1.3), "mfj3": (1, 0.05, 1.1),
        "rfj1": (2, 0.05, 1.3), "rfj2": (2, 0.05, 1.3), "rfj3": (2, 0.05, 1.1),
        "thj0": (4, 0.55, 0.65), "thj1": (4, 0.2, 0.6), "thj2": (4, 0.1, 1.0), "thj3": (4, 0.1, 1.1),
    },
}
NEW_PALM = {"shadow": "rh_palm", "allegro": "palm"}
NEW_TIPS = {"shadow": ["rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal", "rh_thdistal"],
            "allegro": ["ff_tip", "mf_tip", "rf_tip", None, "th_tip"]}
SKIP_MESHES = ("forearm",)   # the Shadow Hand's forearm is left out: the experiments use floating hands


# ----------------------------------------------------------------------------------------- MJCF
def vec(s, n, default):
    return np.array([float(x) for x in s.split()], float) if s else np.array(default, float)


def quat_wxyz_to_R(q):
    q = q / np.linalg.norm(q)
    return Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def parse_mjcf(path: Path) -> dict:
    root = ET.parse(path).getroot()
    defaults = {}

    def walk(el, parent):
        cls = el.get("class", "main")
        merged = {t: dict(a) for t, a in defaults.get(parent, {}).items()} if parent else {}
        for ch in el:
            if ch.tag != "default":
                merged.setdefault(ch.tag, {}).update(ch.attrib)
        defaults[cls] = merged
        for ch in el:
            if ch.tag == "default":
                walk(ch, cls)

    if root.find("default") is not None:
        walk(root.find("default"), None)

    def resolved(el, cls):
        out = dict(defaults.get(cls, {}).get(el.tag, {}))
        out.update(el.attrib)
        return out

    meshdir = path.parent / root.find("compiler").get("meshdir", ".")
    meshes, materials = {}, {}
    for el in root.find("asset"):
        if el.tag == "mesh":
            a = resolved(el, el.get("class", "main"))
            name = a.get("name", Path(a["file"]).stem)
            meshes[name] = {"file": meshdir / a["file"], "scale": vec(a.get("scale"), 3, [1, 1, 1])}
        elif el.tag == "material":
            materials[el.get("name")] = el.get("name")

    bodies = []

    def body(el, parent, childclass):
        cc = el.get("childclass", childclass)
        b = {"name": el.get("name"), "parent": parent, "pos": vec(el.get("pos"), 3, [0, 0, 0]),
             "quat": vec(el.get("quat"), 4, [1, 0, 0, 0]), "joint": None, "geoms": []}
        b["quat"] = b["quat"] / np.linalg.norm(b["quat"])
        idx = len(bodies)
        bodies.append(b)
        for ch in el:
            cls = ch.get("class", cc)
            if ch.tag == "joint":
                a = resolved(ch, cls)
                b["joint"] = {"name": a["name"], "axis": vec(a.get("axis"), 3, [0, 0, 1]) / np.linalg.norm(vec(a.get("axis"), 3, [0, 0, 1])),
                              "range": vec(a.get("range"), 2, [-np.pi, np.pi])}
            elif ch.tag == "geom":
                a = resolved(ch, cls)
                if a.get("type") == "mesh" and a.get("group") == "2" and not a["mesh"].startswith(SKIP_MESHES):
                    q = vec(a.get("quat"), 4, [1, 0, 0, 0])
                    b["geoms"].append({"mesh": a["mesh"], "pos": vec(a.get("pos"), 3, [0, 0, 0]), "quat": q / np.linalg.norm(q),
                                       "mat": a.get("material", "black")})
            elif ch.tag == "body":
                body(ch, idx, cc)

    for el in root.find("worldbody"):
        if el.tag == "body":
            body(el, -1, "main")
    return {"bodies": bodies, "meshes": meshes}


def fk(model, q: dict) -> list:
    """World 4x4 of every body for joint angles q (name -> rad)."""
    out = []
    for b in model["bodies"]:
        T = np.eye(4)
        T[:3, :3] = quat_wxyz_to_R(b["quat"])
        T[:3, 3] = b["pos"]
        if b["joint"] is not None:
            J = np.eye(4)
            J[:3, :3] = Rot.from_rotvec(b["joint"]["axis"] * q.get(b["joint"]["name"], 0.0)).as_matrix()
            T = T @ J
        out.append(T if b["parent"] < 0 else out[b["parent"]] @ T)
    return out


def load_mesh(info) -> trimesh.Trimesh:
    m = trimesh.load(info["file"], force="mesh", process=True)
    m.apply_scale(info["scale"])
    m.merge_vertices()
    return m


def geom_T(g):
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_R(g["quat"])
    T[:3, 3] = g["pos"]
    return T


def rest_q(name, model):
    """Open hand: every synergy joint at its curl-0 angle, clamped to the joint range."""
    q = {}
    for b in model["bodies"]:
        j = b["joint"]
        if j is None:
            continue
        f, q0, k = SYNERGY[name].get(j["name"], (-1, 0.0, 0.0))
        q[j["name"]] = float(np.clip(q0, *j["range"]))
    return q


def surface_samples(name, model, q, per_m2=2.0e6, seed=0):
    """Surface samples in the hand's root frame, each tagged with its body index."""
    rng = np.random.default_rng(seed)
    Ts = fk(model, q)
    pts, owner, cache = [], [], {}
    for bi, b in enumerate(model["bodies"]):
        for g in b["geoms"]:
            m = cache.setdefault(g["mesh"], load_mesh(model["meshes"][g["mesh"]]))
            n = max(30, int(m.area * per_m2))
            p, _ = trimesh.sample.sample_surface(m, n, seed=int(rng.integers(1 << 30)))
            p = p @ geom_T(g)[:3, :3].T + geom_T(g)[:3, 3]           # geom -> body
            pts.append(p @ Ts[bi][:3, :3].T + Ts[bi][:3, 3])           # body -> root
            owner.append(np.full(len(p), bi))
    return np.concatenate(pts), np.concatenate(owner), Ts


# ------------------------------------------------------------------------------ alignment
def frame_from(palm, tips, thumb):
    """Hand frame: d along the fingers, n out of the palm side given by the thumb, b completes it."""
    d = tips - palm
    length = np.linalg.norm(d)
    d /= length
    n = np.cross(d, thumb - palm)
    n /= np.linalg.norm(n)
    b = np.cross(n, d)
    return np.stack([b, n, d], 1), length


def orig_reference(hand: str):
    """Palm centroid, fingertip centroid and thumb tip of the original hand, open, in its base-link frame."""
    fkh = HandFK(hand)
    groups = FINGER_POSTURES[hand].finger_groups
    nf = max(i for g in groups for i, _, _ in g) + 1
    qf = np.zeros(nf, np.float32)
    for g in groups:
        for j, ext, _ in g:
            qf[j] = ext
    q_urdf = fkh.actuated_to_urdf_qpos(torch.tensor(np.concatenate([np.zeros(6, np.float32), qf]))[None])[0]
    tf = fkh.chain.forward_kinematics(q_urdf[None, fkh._urdf_to_chain_idx])
    M = {n: tf[n].get_matrix()[0].numpy().astype(float) for n in fkh.link_meshes}
    Binv = np.linalg.inv(M[ORIG_PALM[hand]])

    def centroid(link):
        v = np.concatenate([np.asarray(m.vertices) for m, _ in fkh.link_meshes[link]])
        v = v @ M[link][:3, :3].T + M[link][:3, 3]
        v = v @ Binv[:3, :3].T + Binv[:3, 3]
        return v.mean(0)

    tips = ORIG_TIPS[hand]
    return centroid(ORIG_PALM[hand]), np.mean([centroid(t) for t in tips[:4]], 0), centroid(tips[4])


def new_reference(name, model, samples, owner):
    idx = {b["name"]: i for i, b in enumerate(model["bodies"])}
    c = lambda body: samples[owner == idx[body]].mean(0)
    tips = [t for t in NEW_TIPS[name][:4] if t]
    return c(NEW_PALM[name]), np.mean([c(t) for t in tips], 0), c(NEW_TIPS[name][4])


# ---------------------------------------------------------------------------- recorded motion
def decode(p):
    return np.array(p[:3], float) / 1e4, np.array(p[3:], float) / 1e4   # pos, quat xyzw


def pose_matrix(p):
    pos, q = decode(p)
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat(q / np.linalg.norm(q)).as_matrix()
    T[:3, 3] = pos
    return T


def curl_model(hand: str):
    """Fingertip distance to the palm link when open and when curled -> curl in [0, 1] for any frame."""
    fkh = HandFK(hand)
    groups = FINGER_POSTURES[hand].finger_groups
    nf = max(i for g in groups for i, _, _ in g) + 1

    def dists(sel):
        qf = np.zeros(nf, np.float32)
        for g in groups:
            for j, ext, cur in g:
                qf[j] = ext if sel == 0 else cur
        q = fkh.actuated_to_urdf_qpos(torch.tensor(np.concatenate([np.zeros(6, np.float32), qf]))[None])[0]
        tf = fkh.chain.forward_kinematics(q[None, fkh._urdf_to_chain_idx])
        base = tf[ORIG_PALM[hand]].get_matrix()[0].numpy()
        return np.array([np.linalg.norm(tf[t].get_matrix()[0].numpy()[:3, 3] - base[:3, 3]) for t in ORIG_TIPS[hand]])

    return dists(0), dists(1)


def mapped_sequence(frames, links, hand, d_open, d_curl):
    """Recorded link poses -> [palm pose (7, 1e-4), curls (5, 1e-2)] per frame."""
    bi = links.index(ORIG_PALM[hand])
    ti = [links.index(t) for t in ORIG_TIPS[hand]]
    out = []
    for fr in frames:
        B = pose_matrix(fr[bi])
        dist = np.array([np.linalg.norm(pose_matrix(fr[t])[:3, 3] - B[:3, 3]) for t in ti])
        curl = np.clip((d_open - dist) / np.maximum(d_open - d_curl, 1e-6), 0, 1)
        out.append(list(fr[bi]) + [int(round(100 * c)) for c in curl])
    return out


# ------------------------------------------------------------------------- contact correction
def synergy_q(name, model, curls):
    q = {}
    for b in model["bodies"]:
        j = b["joint"]
        if j is None:
            continue
        f, q0, k = SYNERGY[name].get(j["name"], (-1, 0.0, 0.0))
        q[j["name"]] = float(np.clip(q0 + (k * curls[f] if f >= 0 else 0.0), *j["range"]))
    return q


def box_signed_distance(points, box_T, half):
    """Signed distance of points to the box surface, plus the outward direction at the closest point."""
    R, t = box_T[:3, :3], box_T[:3, 3]
    q = (points - t) @ R
    over = np.abs(q) - half
    sd = np.linalg.norm(np.maximum(over, 0), axis=1) + np.minimum(over.max(1), 0)
    i = int(np.argmin(sd))
    c = np.clip(q[i], -half, half)
    if sd[i] > 1e-9:
        n = (q[i] - c) / np.linalg.norm(q[i] - c)
    else:
        a = int(np.argmax(over[i]))
        n = np.zeros(3)
        n[a] = np.sign(q[i][a]) or 1.0
    return float(sd[i]), R @ n


def contact_index(boxes):
    xy = np.array([pose_matrix(b)[:2, 3] for b in boxes])
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    hits = np.nonzero(step > 0.0015)[0]
    return int(hits[0]) if len(hits) else 0


def contact_shift(name, model, local_samples, owner, s, R, t, frame_seq, frame_links, box_pose, attach, half):
    """Translation that makes the stand-in touch the box (2 mm gap) at the frame where the real hand started pushing.

    The real hand's 50 particles sit ~1.3 cm off the box even in contact (they are sparse), so the target is
    contact of the stand-in's dense surface, not the particle distance."""
    base = pose_matrix(frame_seq[:7])
    curls = np.array(frame_seq[7:12]) / 100
    Ts = fk(model, synergy_q(name, model, curls))
    root = np.stack([Ts[b][:3, :3] @ p + Ts[b][:3, 3] for p, b in zip(local_samples, owner)])
    world = (s * root) @ R.T + t
    world = world @ base[:3, :3].T + base[:3, 3]
    orig = np.stack([pose_matrix(frame_links[a[0]])[:3, :3] @ (np.array(a[1:]) / 1e5) + pose_matrix(frame_links[a[0]])[:3, 3]
                     for a in attach])
    B = pose_matrix(box_pose)
    d_new, n = box_signed_distance(world, B, half)
    d_orig, _ = box_signed_distance(orig, B, half)
    return -(d_new - 0.002) * n, d_new, d_orig


# ----------------------------------------------------------------------------------- export
def export_glb(name, model, out_dir: Path) -> None:
    scene = trimesh.Scene()
    used = sorted({g["mesh"] for b in model["bodies"] for g in b["geoms"]})
    for mname in used:
        m = load_mesh(model["meshes"][mname])
        shaded = trimesh.graph.smooth_shade(m, angle=np.radians(35))
        scene.add_geometry(shaded, node_name=mname, geom_name=mname)
    data = scene.export(file_type="glb", include_normals=True)
    (out_dir / f"{name}.glb").write_bytes(data)
    print(f"[{name}] {len(used)} meshes, {sum(len(load_mesh(model['meshes'][u]).faces) for u in used)} triangles, "
          f"{len(data) / 1e6:.2f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", required=True, type=Path)
    ap.add_argument("--site", required=True, type=Path)
    args = ap.parse_args()
    models_dir, data_dir = args.site / "public" / "models", args.site / "data"
    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    story3d = json.loads((REPO / "outputs/story3d_data.json").read_text())
    numbers = json.loads((REPO / "outputs/story_data.json").read_text())
    files = {"shadow": "shadow_hand/right_hand.xml", "allegro": "wonik_allegro/right_hand.xml"}
    out = {"hands": {}, "half": story3d["half"], "canon": story3d["canon"]}

    for name in ("allegro", "shadow"):
        model = parse_mjcf(args.menagerie / files[name])
        export_glb(name, model, models_dir)
        q0 = rest_q(name, model)
        samples, owner, Ts = surface_samples(name, model, q0)

        # 50 surface points, attached to their bodies (body frame, unscaled)
        _, pick = farthest_point_sampling_np(samples.astype(np.float32), 50)
        points = []
        for i in pick:
            bi = int(owner[i])
            Tinv = np.linalg.inv(Ts[bi])
            p = Tinv[:3, :3] @ samples[i] + Tinv[:3, 3]
            points.append([bi] + [round(float(v), 5) for v in p])

        # rigid map: stand-in root frame -> original palm-link frame, scaled to the original hand's length
        hand = ORIG[name]
        F_o, L_o = frame_from(*orig_reference(hand))
        F_n, L_n = frame_from(*new_reference(name, model, samples, owner))
        R = F_o @ F_n.T
        s = L_o / L_n
        # anchor on the fingertips: pushes are made with the fingers, so contact matters most there
        c_o = orig_reference(hand)[1]
        c_n = new_reference(name, model, samples, owner)[1]
        t = c_o - s * R @ c_n

        # cover pose: fingers up (+z), palm toward the camera (-y), centred on the origin
        F, _ = frame_from(*new_reference(name, model, samples, owner))
        Rh = np.stack([F[:, 0], -F[:, 1], F[:, 2]], 0)          # rows: b -> x, n -> -y, d -> z
        if np.linalg.det(Rh) < 0:
            Rh[0] *= -1
        pts_h = (s * samples) @ Rh.T
        ch = (pts_h.min(0) + pts_h.max(0)) / 2

        bodies = []
        for b in model["bodies"]:
            j = b["joint"]
            entry = {"name": b["name"], "parent": b["parent"], "pos": np.round(b["pos"], 6).tolist(),
                     "quat": np.round(b["quat"], 6).tolist(), "geoms": [
                         {"mesh": g["mesh"], "pos": np.round(g["pos"], 6).tolist(), "quat": np.round(g["quat"], 6).tolist(),
                          "mat": g["mat"]} for g in b["geoms"]]}
            if j is not None:
                f, a0, k = SYNERGY[name].get(j["name"], (-1, 0.0, 0.0))
                entry["joint"] = {"name": j["name"], "axis": np.round(j["axis"], 6).tolist(),
                                  "range": np.round(j["range"], 5).tolist(), "finger": f, "q0": a0, "k": k}
            bodies.append(entry)

        d_open, d_curl = curl_model(hand)
        H = story3d["hands"][hand]
        links = H["links"]
        seq = lambda frames: mapped_sequence(frames, links, hand, d_open, d_curl)
        local_samples = np.stack([np.linalg.inv(Ts[b])[:3, :3] @ p + np.linalg.inv(Ts[b])[:3, 3] for p, b in zip(samples, owner)])
        half = np.array(story3d["half"])

        def shifted(run_links, run_box, contact=None):
            frames = seq(run_links)
            c = contact_index(run_box) if contact is None else contact
            d, dn, do = contact_shift(name, model, local_samples, owner, s, R, t, frames[c], run_links[c], run_box[c], H["attach"], half)
            print(f"    contact frame {c}: stand-in {100 * dn:+.1f} cm, original {100 * do:+.1f} cm -> shift {100 * np.linalg.norm(d):.1f} cm")
            return frames, [int(round(v * 1e4)) for v in d]
        out["hands"][name] = {
            "experimentHand": hand,
            "scale": round(float(s), 5),
            "align": {"pos": np.round(t, 6).tolist(), "quat": np.round(Rot.from_matrix(R).as_quat(), 6).tolist()},
            "hero": {"pos": np.round(-ch, 6).tolist(), "quat": np.round(Rot.from_matrix(Rh).as_quat(), 6).tolist()},
            "bodies": bodies,
            "points": points,
            "joints": sum(1 for b in bodies if "joint" in b),
        }
        runs = out["hands"][name]
        runs["train"] = []
        for tr in H["train"]:
            frames, shift = shifted(tr["links"], tr["box"], tr["contact"])
            runs["train"].append({"seq": frames, "shift": shift, "box": tr["box"], "contact": tr["contact"]})
        frames, shift = shifted(H["fresh"]["links"], H["fresh"]["box"])
        runs["fresh"] = {"seq": frames, "shift": shift, "box": H["fresh"]["box"], "pred": H["fresh"]["pred"], "gap": H["fresh"]["gap"]}
        frames, shift = shifted(H["mpc"]["links"], H["mpc"]["box"])
        runs["mpc"] = {"seq": frames, "shift": shift, "box": H["mpc"]["box"], "pred": H["mpc"]["pred"], "goal": H["mpc"]["goal"]}
        print(f"[{name}] stands in for {hand}: scale {s:.3f}, {len(bodies)} bodies, {out['hands'][name]['joints']} joints")

    out["numbers"] = {k: numbers[k] for k in ("history", "perHand", "closedLoop")}
    out["numbers"]["fresh"] = {h: {k: v for k, v in numbers["fresh"][h].items() if k != "track"} for h in numbers["fresh"]}
    p = data_dir / "story.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {p} ({p.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
