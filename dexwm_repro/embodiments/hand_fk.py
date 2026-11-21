"""Exact batched Forward Kinematics (Phi_e) and deterministic FPS hand particle sampling."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import pytorch_kinematics as pk
import torch
import trimesh


REPO_ROOT = Path(__file__).resolve().parent.parent
ASSET_URDF_DIR = REPO_ROOT / "assets" / "robot_hand_urdf"
CANONICAL_DIR = REPO_ROOT / "assets" / "canonical"


ROOT_JOINT_NAMES = [
    "root_x_axis_joint",
    "root_y_axis_joint",
    "root_z_axis_joint",
    "root_x_rot_joint",
    "root_y_rot_joint",
    "root_z_rot_joint",
]


@dataclass(frozen=True)
class HandSpecConfig:
    name: str
    uid: str
    dof: int
    urdf_rel_path: str
    urdf_finger_joints: Tuple[str, ...]
    actuated_finger_joints: Tuple[str, ...]
    tip_link_names: Tuple[str, ...]
    palm_link_name: str
    exclude_visual_links: Tuple[str, ...]
    base_qpos_default: Tuple[float, ...]
    mimic_coupling: Dict[str, Tuple[str, float, float]]  # child -> (parent, mult, offset)


ABILITY_MIMIC_MULT = 1.05851325
ABILITY_MIMIC_OFFSET = 0.72349796

HAND_SPECS: Dict[str, HandSpecConfig] = {
    "ability_hand": HandSpecConfig(
        name="ability_hand",
        uid="dexwm_ability_hand_right",
        dof=6,
        urdf_rel_path="ability_hand_urdf/ability_hand_right_floating.urdf",
        urdf_finger_joints=(
            "thumb_q1", "thumb_q2",
            "index_q1", "index_q2",
            "middle_q1", "middle_q2",
            "ring_q1", "ring_q2",
            "pinky_q1", "pinky_q2",
        ),
        actuated_finger_joints=(
            "thumb_q1", "thumb_q2",
            "index_q1", "middle_q1", "ring_q1", "pinky_q1",
        ),
        tip_link_names=("thumb_tip", "index_tip", "middle_tip", "ring_tip"),
        palm_link_name="thumb_base",
        exclude_visual_links=("base",),  # Exclude forearm/wrist cuff; keep palm + 5 fingers
        base_qpos_default=(0.0, 0.0, 0.25, 0.0, float(np.pi), 0.0),
        mimic_coupling={
            "index_q2": ("index_q1", ABILITY_MIMIC_MULT, ABILITY_MIMIC_OFFSET),
            "middle_q2": ("middle_q1", ABILITY_MIMIC_MULT, ABILITY_MIMIC_OFFSET),
            "ring_q2": ("ring_q1", ABILITY_MIMIC_MULT, ABILITY_MIMIC_OFFSET),
            "pinky_q2": ("pinky_q1", ABILITY_MIMIC_MULT, ABILITY_MIMIC_OFFSET),
        },
    ),
    "xhand": HandSpecConfig(
        name="xhand",
        uid="dexwm_xhand_right",
        dof=12,
        urdf_rel_path="xhand_urdf/xhand_right_floating.urdf",
        urdf_finger_joints=(
            "right_hand_thumb_bend_joint",
            "right_hand_thumb_rota_joint1",
            "right_hand_thumb_rota_joint2",
            "right_hand_index_bend_joint",
            "right_hand_index_joint1",
            "right_hand_index_joint2",
            "right_hand_mid_joint1",
            "right_hand_mid_joint2",
            "right_hand_ring_joint1",
            "right_hand_ring_joint2",
            "right_hand_pinky_joint1",
            "right_hand_pinky_joint2",
        ),
        actuated_finger_joints=(
            "right_hand_thumb_bend_joint",
            "right_hand_thumb_rota_joint1",
            "right_hand_thumb_rota_joint2",
            "right_hand_index_bend_joint",
            "right_hand_index_joint1",
            "right_hand_index_joint2",
            "right_hand_mid_joint1",
            "right_hand_mid_joint2",
            "right_hand_ring_joint1",
            "right_hand_ring_joint2",
            "right_hand_pinky_joint1",
            "right_hand_pinky_joint2",
        ),
        tip_link_names=(
            "right_hand_thumb_rota_tip",
            "right_hand_index_rota_tip",
            "right_hand_mid_tip",
            "right_hand_ring_tip",
            "right_hand_pinky_tip",
        ),
        palm_link_name="right_hand_link",
        exclude_visual_links=("right_hand_ee_link",),  # Keep palm + 5 fingers
        base_qpos_default=(0.0, 0.0, 0.25, 0.0, float(np.pi), 0.0),
        mimic_coupling={},
    ),
    # Third embodiment, never used for training: tests transfer to an unseen hand
    "allegro": HandSpecConfig(
        name="allegro",
        uid="dexwm_allegro_right",
        dof=16,
        urdf_rel_path="allegro_urdf/allegro_right_floating.urdf",
        urdf_finger_joints=("ffj0", "ffj1", "ffj2", "ffj3", "mfj0", "mfj1", "mfj2", "mfj3", "rfj0", "rfj1", "rfj2", "rfj3", "thj0", "thj1", "thj2", "thj3",),
        actuated_finger_joints=("ffj0", "ffj1", "ffj2", "ffj3", "mfj0", "mfj1", "mfj2", "mfj3", "rfj0", "rfj1", "rfj2", "rfj3", "thj0", "thj1", "thj2", "thj3",),
        tip_link_names=("th_tip", "ff_tip", "mf_tip", "rf_tip"),
        palm_link_name="palm",
        exclude_visual_links=(),
        base_qpos_default=(0.0, 0.0, 0.25, 0.0, float(np.pi), 0.0),
        mimic_coupling={},
    ),
}

UID_TO_HAND = {spec.uid: name for name, spec in HAND_SPECS.items()}


def farthest_point_sampling_np(points: np.ndarray, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic Farthest Point Sampling starting from index 0."""
    n_pts = points.shape[0]
    assert n_samples <= n_pts, f"Cannot sample {n_samples} from {n_pts} points"
    selected = np.zeros(n_samples, dtype=np.int64)
    dists = np.full(n_pts, np.inf, dtype=np.float64)
    curr = 0
    for i in range(n_samples):
        selected[i] = curr
        diff = points - points[curr]
        d2 = np.sum(diff * diff, axis=1)
        dists = np.minimum(dists, d2)
        curr = int(np.argmax(dists))
    return points[selected], selected


def _rpy_to_matrix(rpy: Tuple[float, float, float]) -> np.ndarray:
    r, p, y = rpy
    return trimesh.transformations.euler_matrix(r, p, y, axes="sxyz")[:3, :3]


def _parse_urdf_visuals_and_limits(
    urdf_path: Path,
) -> Tuple[Dict[str, List[Tuple[trimesh.Trimesh, np.ndarray]]], Dict[str, Tuple[float, float]]]:
    """Extract per-link meshes transformed into link frame + joint limits from URDF."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    urdf_dir = urdf_path.parent

    link_meshes: Dict[str, List[Tuple[trimesh.Trimesh, np.ndarray]]] = {}
    for link_el in root.findall("link"):
        lname = link_el.attrib["name"]
        items: List[Tuple[trimesh.Trimesh, np.ndarray]] = []
        for vis_el in link_el.findall("visual"):
            geom_el = vis_el.find("geometry")
            if geom_el is None:
                continue
            mesh_el = geom_el.find("mesh")
            if mesh_el is None:
                continue
            rel_mesh = mesh_el.attrib["filename"]
            mesh_file = (urdf_dir / rel_mesh).resolve()
            scale_str = mesh_el.attrib.get("scale", "1 1 1")
            scale = np.array([float(x) for x in scale_str.split()], dtype=np.float64)

            orig_el = vis_el.find("origin")
            xyz = np.zeros(3, dtype=np.float64)
            rpy = (0.0, 0.0, 0.0)
            if orig_el is not None:
                if "xyz" in orig_el.attrib:
                    xyz = np.array([float(x) for x in orig_el.attrib["xyz"].split()], dtype=np.float64)
                if "rpy" in orig_el.attrib:
                    vals = [float(x) for x in orig_el.attrib["rpy"].split()]
                    rpy = (vals[0], vals[1], vals[2])

            loaded = trimesh.load(mesh_file, force="mesh")
            if isinstance(loaded, trimesh.Scene):
                loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
            mesh = loaded.copy()
            mesh.apply_scale(scale)

            tf = np.eye(4, dtype=np.float64)
            tf[:3, :3] = _rpy_to_matrix(rpy)
            tf[:3, 3] = xyz
            mesh.apply_transform(tf)
            items.append((mesh, tf))
        if items:
            link_meshes[lname] = items

    joint_limits: Dict[str, Tuple[float, float]] = {}
    for joint_el in root.findall("joint"):
        jname = joint_el.attrib["name"]
        lim_el = joint_el.find("limit")
        if lim_el is not None:
            low = float(lim_el.attrib.get("lower", -np.pi))
            high = float(lim_el.attrib.get("upper", np.pi))
            joint_limits[jname] = (low, high)
        else:
            joint_limits[jname] = (-np.pi, np.pi)

    return link_meshes, joint_limits


class HandFK:
    """Exact differentiable/batched Forward Kinematics Phi_e: R^{B x n_e} -> R^{B x N_e x 3}."""

    def __init__(
        self,
        hand_name: str,
        num_particles: int = 50,
        device: str = "cpu",
        canonical_dir: Optional[Path] = None,
    ):
        assert hand_name in HAND_SPECS, f"Unknown hand: {hand_name}"
        self.spec = HAND_SPECS[hand_name]
        self.hand_name = hand_name
        self.num_particles = num_particles
        self.device = torch.device(device)
        self.urdf_path = ASSET_URDF_DIR / self.spec.urdf_rel_path
        self.canonical_dir = canonical_dir or CANONICAL_DIR

        with open(self.urdf_path, "rb") as f:
            urdf_bytes = f.read()
        self.chain = pk.build_chain_from_urdf(urdf_bytes).to(dtype=torch.float32, device=self.device)
        self.chain_joint_names: List[str] = list(self.chain.get_joint_parameter_names())

        self.all_urdf_joints: List[str] = ROOT_JOINT_NAMES + list(self.spec.urdf_finger_joints)
        self.actuated_joints: List[str] = ROOT_JOINT_NAMES + list(self.spec.actuated_finger_joints)

        self.link_meshes, self.joint_limits = _parse_urdf_visuals_and_limits(self.urdf_path)

        # Build joint index lookup from all_urdf_joints into chain_joint_names
        self._urdf_to_chain_idx = [self.all_urdf_joints.index(jn) for jn in self.chain_joint_names]

        # Build joint lower/upper tensors
        self.urdf_lower = torch.tensor(
            [self.joint_limits[j][0] for j in self.all_urdf_joints],
            dtype=torch.float32,
            device=self.device,
        )
        self.urdf_upper = torch.tensor(
            [self.joint_limits[j][1] for j in self.all_urdf_joints],
            dtype=torch.float32,
            device=self.device,
        )
        self.act_lower = torch.tensor(
            [self.joint_limits[j][0] for j in self.actuated_joints],
            dtype=torch.float32,
            device=self.device,
        )
        self.act_upper = torch.tensor(
            [self.joint_limits[j][1] for j in self.actuated_joints],
            dtype=torch.float32,
            device=self.device,
        )

        # Load or generate deterministic canonical link-local particle attachment
        self.particle_link_names, self.local_points_by_link = self._load_or_create_canonical_particles()

    def to(self, device: torch.device) -> "HandFK":
        self.device = torch.device(device)
        self.chain = self.chain.to(dtype=torch.float32, device=self.device)
        self.urdf_lower = self.urdf_lower.to(self.device)
        self.urdf_upper = self.urdf_upper.to(self.device)
        self.act_lower = self.act_lower.to(self.device)
        self.act_upper = self.act_upper.to(self.device)
        self.local_points_by_link = {
            k: v.to(self.device) for k, v in self.local_points_by_link.items()
        }
        return self

    def actuated_to_urdf_qpos(self, q_act: torch.Tensor) -> torch.Tensor:
        """Expand actuated q (6 root + dof finger joints) to full URDF qpos (with mimic coupling)."""
        single = q_act.ndim == 1
        if single:
            q_act = q_act.unsqueeze(0)
        bsz = q_act.shape[0]
        assert q_act.shape[1] == len(self.actuated_joints), (
            f"Expected {len(self.actuated_joints)} actuated dims, got {q_act.shape[1]}"
        )

        act_map = {name: q_act[:, idx] for idx, name in enumerate(self.actuated_joints)}
        cols = []
        for jname in self.all_urdf_joints:
            if jname in act_map:
                val = act_map[jname]
            elif jname in self.spec.mimic_coupling:
                parent, mult, offset = self.spec.mimic_coupling[jname]
                val = act_map[parent] * mult + offset
            else:
                raise KeyError(f"Unmapped URDF joint {jname}")
            low, high = self.joint_limits[jname]
            cols.append(torch.clamp(val, low, high))

        q_urdf = torch.stack(cols, dim=-1)
        return q_urdf.squeeze(0) if single else q_urdf

    def urdf_to_actuated_qpos(self, q_urdf: torch.Tensor) -> torch.Tensor:
        """Extract actuated DoF coordinates from full URDF qpos."""
        idx = [self.all_urdf_joints.index(j) for j in self.actuated_joints]
        return q_urdf[..., idx]

    def _load_or_create_canonical_particles(self) -> Tuple[List[str], Dict[str, torch.Tensor]]:
        self.canonical_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.canonical_dir / f"{self.hand_name}_n{self.num_particles}.npz"

        if cache_path.exists():
            data = np.load(cache_path, allow_pickle=False)
            link_names = [str(s) for s in data["link_names"].tolist()]
            local_pts = data["local_pts"].astype(np.float32)
            link_idx = data["link_idx"].astype(np.int64)
        else:
            # Sample dense surface points across valid hand links in canonical fingers_down pose
            rng = np.random.default_rng(0)
            q_canon = torch.zeros((1, len(self.all_urdf_joints)), dtype=torch.float32, device=self.device)
            q_canon[0, :6] = torch.tensor(self.spec.base_qpos_default, dtype=torch.float32, device=self.device)
            # Apply mimic offset at zero q1 if any
            q_act_zero = self.urdf_to_actuated_qpos(q_canon)
            q_canon = self.actuated_to_urdf_qpos(q_act_zero)

            th = {jn: q_canon[:, idx] for idx, jn in enumerate(self.chain_joint_names)}
            # Map from urdf order to chain order
            q_chain = q_canon[:, self._urdf_to_chain_idx]
            fk_transforms = self.chain.forward_kinematics(q_chain)

            valid_links = [
                ln for ln in sorted(self.link_meshes.keys())
                if ln not in self.spec.exclude_visual_links
            ]
            dense_world_list = []
            dense_local_list = []
            dense_link_idx_list = []

            for l_idx, lname in enumerate(valid_links):
                meshes = [m for m, _ in self.link_meshes[lname]]
                merged = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
                n_dense = max(200, int(round(merged.area * 250000)))
                n_dense = min(n_dense, 4000)
                # Deterministic surface sampling
                np.random.seed(1000 + l_idx)
                pts_local, _ = trimesh.sample.sample_surface(merged, n_dense)
                pts_local = pts_local.astype(np.float32)

                tf_mat = fk_transforms[lname].get_matrix()[0].detach().cpu().numpy()
                pts_world = pts_local @ tf_mat[:3, :3].T + tf_mat[:3, 3]

                dense_world_list.append(pts_world)
                dense_local_list.append(pts_local)
                dense_link_idx_list.append(np.full(n_dense, l_idx, dtype=np.int64))

            all_world = np.concatenate(dense_world_list, axis=0)
            all_local = np.concatenate(dense_local_list, axis=0)
            all_lidx = np.concatenate(dense_link_idx_list, axis=0)

            _, fps_idx = farthest_point_sampling_np(all_world, self.num_particles)
            link_names = valid_links
            local_pts = all_local[fps_idx].astype(np.float32)
            link_idx = all_lidx[fps_idx].astype(np.int64)

            np.savez(
                cache_path,
                link_names=np.array(link_names),
                local_pts=local_pts,
                link_idx=link_idx,
            )

        grouped: Dict[str, torch.Tensor] = {}
        for l_idx, lname in enumerate(link_names):
            mask = link_idx == l_idx
            if np.any(mask):
                grouped[lname] = torch.tensor(local_pts[mask], dtype=torch.float32, device=self.device)
        return list(grouped.keys()), grouped

    def forward_urdf(self, q_urdf: torch.Tensor) -> torch.Tensor:
        """Compute particle positions X^(e) [B, N_e, 3] from full URDF qpos [B, D_urdf]."""
        single = q_urdf.ndim == 1
        if single:
            q_urdf = q_urdf.unsqueeze(0)

        bsz = q_urdf.shape[0]
        q_chain = q_urdf[:, self._urdf_to_chain_idx].to(self.device)
        fk_transforms = self.chain.forward_kinematics(q_chain)

        chunks = []
        for lname in self.particle_link_names:
            pts = self.local_points_by_link[lname]  # [K, 3]
            mat = fk_transforms[lname].get_matrix().reshape(bsz, 4, 4)
            rot = mat[:, :3, :3]
            trans = mat[:, :3, 3]
            world_pts = torch.einsum("bij,kj->bki", rot, pts) + trans[:, None, :]
            chunks.append(world_pts)

        out = torch.cat(chunks, dim=1)
        return out.squeeze(0) if single else out

    def forward_actuated(self, q_act: torch.Tensor) -> torch.Tensor:
        """Compute particle positions X^(e) [B, N_e, 3] from actuated DoF vector q_act."""
        q_urdf = self.actuated_to_urdf_qpos(q_act.to(self.device))
        return self.forward_urdf(q_urdf)
