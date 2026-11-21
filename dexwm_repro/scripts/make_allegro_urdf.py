"""Build a floating Allegro Hand URDF (a third, unseen embodiment) from MuJoCo Menagerie's MJCF.

The six floating-base joints are copied from the XHand URDF so the Allegro is driven exactly like the other
two hands. A fixed mount joint rotates the Allegro so that its fingers and palm face the same directions as
the XHand's at the same root pose; push primitives and finger postures then work unchanged.

    python -I scripts/make_allegro_urdf.py --mjcf ../dexwm-site/vendor/menagerie/wonik_allegro/right_hand.xml
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "site"))

from build_site_data import fk, frame_from, load_mesh, parse_mjcf, quat_wxyz_to_R  # noqa: E402
from embodiments.hand_fk import HandFK  # noqa: E402

OUT = REPO / "assets" / "robot_hand_urdf" / "allegro_urdf"
TIPS = ["ff_tip", "mf_tip", "rf_tip"]


def rpy(R):
    return " ".join(f"{v:.6f}" for v in Rot.from_matrix(R).as_euler("xyz"))


def xyz(p):
    return " ".join(f"{v:.6f}" for v in p)


def centroid(model, Ts, body):
    i = next(k for k, b in enumerate(model["bodies"]) if b["name"] == body)
    pts = []
    for g in model["bodies"][i]["geoms"]:
        m = load_mesh(model["meshes"][g["mesh"]])
        G = np.eye(4)
        G[:3, :3] = quat_wxyz_to_R(g["quat"])
        G[:3, 3] = g["pos"]
        v = np.asarray(m.vertices) @ G[:3, :3].T + G[:3, 3]
        pts.append(v @ Ts[i][:3, :3].T + Ts[i][:3, 3])
    return np.concatenate(pts).mean(0)


def xhand_frame():
    """Palm, fingertip and thumb centroids of the XHand in the floating-root frame (root joints at 0)."""
    fkh = HandFK("xhand")
    q = torch.zeros(1, len(fkh.all_urdf_joints))
    tf = fkh.chain.forward_kinematics(q[:, fkh._urdf_to_chain_idx])

    def c(link):
        M = tf[link].get_matrix()[0].numpy()
        v = np.concatenate([np.asarray(m.vertices) for m, _ in fkh.link_meshes[link]])
        return (v @ M[:3, :3].T + M[:3, 3]).mean(0)

    tips = np.mean([c(t) for t in ["right_hand_index_rota_tip", "right_hand_mid_tip", "right_hand_ring_tip"]], 0)
    return c("right_hand_link"), tips, c("right_hand_thumb_rota_tip")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjcf", required=True, type=Path)
    args = ap.parse_args()
    model = parse_mjcf(args.mjcf)
    # palm body at identity, fingers straight
    model["bodies"][0]["quat"] = np.array([1.0, 0, 0, 0])
    q = {b["joint"]["name"]: float(np.clip(0.0, *b["joint"]["range"])) for b in model["bodies"] if b["joint"]}
    Ts = fk(model, q)
    a_palm, a_tips, a_thumb = centroid(model, Ts, "palm"), np.mean([centroid(model, Ts, t) for t in TIPS], 0), centroid(model, Ts, "th_tip")
    F_a, _ = frame_from(a_palm, a_tips, a_thumb)
    x_palm, x_tips, x_thumb = xhand_frame()
    F_x, _ = frame_from(x_palm, x_tips, x_thumb)
    R = F_x @ F_a.T
    t = x_palm - R @ a_palm

    (OUT / "meshes").mkdir(parents=True, exist_ok=True)
    used = {g["mesh"] for b in model["bodies"] for g in b["geoms"]}
    for m in used:
        shutil.copy(model["meshes"][m]["file"], OUT / "meshes" / Path(model["meshes"][m]["file"]).name)

    xhand = (REPO / "assets/robot_hand_urdf/xhand_urdf/xhand_right_floating.urdf").read_text()
    head = xhand[: xhand.index("</joint>", xhand.index('name="root_z_rot_joint"')) + len("</joint>")]
    head = re.sub(r'<robot name="[^"]*">', '<robot name="allegro_right_floating">', head)
    head = re.sub(r"<mujoco>.*?</mujoco>", "", head, flags=re.S)
    head = head.replace("right_hand_link_rotY180_root", "allegro_mount")

    inertial = ('<inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="0.05"/>'
                '<inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/></inertial>')
    parts = [head, f'\n  <link name="allegro_mount">{inertial}</link>',
             f'\n  <joint name="allegro_mount_joint" type="fixed"><origin xyz="{xyz(t)}" rpy="{rpy(R)}"/>'
             f'<parent link="allegro_mount"/><child link="palm"/></joint>']
    for b in model["bodies"]:
        geo = ""
        for g in b["geoms"]:
            f = Path(model["meshes"][g["mesh"]]["file"]).name
            o = f'<origin xyz="{xyz(g["pos"])}" rpy="{rpy(quat_wxyz_to_R(g["quat"]))}"/>'
            geo += (f'<visual>{o}<geometry><mesh filename="meshes/{f}"/></geometry></visual>'
                    f'<collision>{o}<geometry><mesh filename="meshes/{f}"/></geometry></collision>')
        parts.append(f'\n  <link name="{b["name"]}">{inertial}{geo}</link>')
        if b["parent"] < 0:
            continue
        parent = model["bodies"][b["parent"]]["name"]
        o = f'<origin xyz="{xyz(b["pos"])}" rpy="{rpy(quat_wxyz_to_R(b["quat"]))}"/>'
        j = b["joint"]
        if j:
            parts.append(f'\n  <joint name="{j["name"]}" type="revolute">{o}<parent link="{parent}"/><child link="{b["name"]}"/>'
                         f'<axis xyz="{xyz(j["axis"])}"/><limit effort="10" lower="{j["range"][0]:.4f}" upper="{j["range"][1]:.4f}" velocity="3"/></joint>')
        else:
            parts.append(f'\n  <joint name="{b["name"]}_fixed" type="fixed">{o}<parent link="{parent}"/><child link="{b["name"]}"/></joint>')
    parts.append("\n</robot>\n")
    (OUT / "allegro_right_floating.urdf").write_text("".join(parts))
    shutil.copy(args.mjcf.parent / "LICENSE", OUT / "LICENSE")
    print("joints:", [b["joint"]["name"] for b in model["bodies"] if b["joint"]])
    print("wrote", OUT / "allegro_right_floating.urdf")


if __name__ == "__main__":
    main()
