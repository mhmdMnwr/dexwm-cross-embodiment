"""Shared x-y plane pushing primitives and finger contact posture utilities.

Implements Section III-D of arXiv:2511.01177v3:
- Pushing constrained to fixed x-y plane
- Straight-line trajectory in end-effector frame perturbed with Gaussian noise
- Randomized number of fingers making contact with the box
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch

from embodiments.hand_fk import HandFK


@dataclass(frozen=True)
class FingerPostureConfig:
    # Each entry maps finger index -> list of (actuated_finger_idx, extended_val, curled_val)
    finger_groups: Tuple[Tuple[Tuple[int, float, float], ...], ...]


# Actuated finger joint indices correspond strictly to HAND_SPECS[name].actuated_finger_joints
FINGER_POSTURES: Dict[str, FingerPostureConfig] = {
    "ability_hand": FingerPostureConfig(
        # 6 actuated dims: [thumb_q1, thumb_q2, index_q1, middle_q1, ring_q1, pinky_q1]
        finger_groups=(
            ((0, -0.35, -1.6), (1, 0.25, 1.5)),  # Thumb
            ((2, 0.15, 1.4),),                    # Index
            ((3, 0.15, 1.4),),                    # Middle
            ((4, 0.15, 1.4),),                    # Ring
            ((5, 0.15, 1.4),),                    # Pinky
        )
    ),
    "xhand": FingerPostureConfig(
        # 12 actuated dims:
        # 0:thumb_bend, 1:thumb_rota1, 2:thumb_rota2,
        # 3:index_bend, 4:index_1, 5:index_2,
        # 6:mid_1, 7:mid_2, 8:ring_1, 9:ring_2, 10:pinky_1, 11:pinky_2
        finger_groups=(
            ((0, 0.25, 1.2), (1, 0.2, 0.8), (2, 0.15, 1.1)),  # Thumb
            ((3, 0.0, 0.0), (4, 0.15, 1.25), (5, 0.15, 1.25)), # Index
            ((6, 0.15, 1.25), (7, 0.15, 1.25)),                # Middle
            ((8, 0.15, 1.25), (9, 0.15, 1.25)),                # Ring
            ((10, 0.15, 1.25), (11, 0.15, 1.25)),              # Pinky
        )
    ),
    "allegro": FingerPostureConfig(
        # 16 actuated dims: ff 0-3, mf 4-7, rf 8-11, thumb 12-15 (no little finger)
        finger_groups=(
            ((12, 0.6, 1.2), (13, 0.2, 0.9), (14, 0.1, 1.0), (15, 0.1, 1.1)),   # Thumb
            ((0, 0.0, 0.0), (1, 0.1, 1.3), (2, 0.1, 1.3), (3, 0.1, 1.1)),       # Index
            ((4, 0.0, 0.0), (5, 0.1, 1.3), (6, 0.1, 1.3), (7, 0.1, 1.1)),       # Middle
            ((8, 0.0, 0.0), (9, 0.1, 1.3), (10, 0.1, 1.3), (11, 0.1, 1.1)),     # Ring
        )
    ),
}


def sample_finger_postures(
    hand_name: str,
    batch_size: int,
    rng: np.random.Generator,
    min_fingers: int = 1,
    max_fingers: int = 5,
) -> np.ndarray:
    """Sample finger joint vectors with randomly selected contact fingers (extended vs curled)."""
    cfg = FINGER_POSTURES[hand_name]
    n_fingers = len(cfg.finger_groups)
    n_dof = max(idx for grp in cfg.finger_groups for idx, _, _ in grp) + 1
    out = np.zeros((batch_size, n_dof), dtype=np.float32)

    for b in range(batch_size):
        k = int(rng.integers(min_fingers, min(max_fingers, n_fingers) + 1))
        active = set(rng.choice(n_fingers, size=k, replace=False).tolist())
        for f_idx, grp in enumerate(cfg.finger_groups):
            use_extended = f_idx in active
            for j_idx, ext_v, curl_v in grp:
                base_v = ext_v if use_extended else curl_v
                out[b, j_idx] = base_v + float(rng.normal(0.0, 0.06))
    return out


def compute_fingertip_offset_xy(
    hand_fk: HandFK,
    yaw: torch.Tensor,
    finger_q: torch.Tensor,
    clearance: float = 0.008,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (xy_center_of_lowest_particles [B, 2], push_root_z [B]) for given yaw & fingers.

    Returns:
        tip_offset_xy: [B, 2] offset from root (0, 0) to the contact cluster centroid in x-y.
        push_z: [B] root_z placing lowest particle at `clearance` above z=0.
    """
    bsz = yaw.shape[0]
    device = hand_fk.device
    q_zero = torch.zeros((bsz, 6 + hand_fk.spec.dof), dtype=torch.float32, device=device)
    q_zero[:, 4] = float(np.pi)  # ry = pi (palm/fingers pointing downward)
    q_zero[:, 5] = yaw.to(device)
    q_zero[:, 6:] = finger_q.to(device)

    with torch.no_grad():
        pts = hand_fk.forward_actuated(q_zero)  # [B, N_e, 3]
        min_z = pts[:, :, 2].min(dim=1).values  # [B]
        # Contact region = particles within 4.5 cm vertically of the lowest fingertip
        low_mask = pts[:, :, 2] <= (min_z[:, None] + 0.045)
        weights = low_mask.to(pts.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp(min=1.0)
        tip_offset_xy = (pts[:, :, :2] * weights).sum(dim=1) / denom  # [B, 2]
        push_z = -min_z + clearance
    return tip_offset_xy, push_z


def build_push_qpos_batch(
    hand_fk: HandFK,
    contact_start_xy: torch.Tensor,
    yaw: torch.Tensor,
    finger_q: torch.Tensor,
    step_deltas_xy: torch.Tensor,
    clearance: float = 0.008,
) -> torch.Tensor:
    """Construct actuated joint trajectories q_{0:H} [B, H+1, 6 + dof] for x-y pushing.

    Args:
        contact_start_xy: [B, 2] desired world (x, y) of contact cluster at t=0.
        yaw: [B] wrist z-rotation.
        finger_q: [B, dof] finger configuration held during the push.
        step_deltas_xy: [B, H, 2] per-step x-y displacement of the hand.
        clearance: Minimum height above table z=0.
    """
    bsz, horizon, _ = step_deltas_xy.shape
    device = hand_fk.device
    tip_offset_xy, push_z = compute_fingertip_offset_xy(hand_fk, yaw, finger_q, clearance=clearance)

    root_xy_0 = contact_start_xy.to(device) - tip_offset_xy  # [B, 2]
    cum_deltas = torch.cat(
        [torch.zeros((bsz, 1, 2), device=device, dtype=torch.float32), torch.cumsum(step_deltas_xy.to(device), dim=1)],
        dim=1,
    )  # [B, H+1, 2]

    q_traj = torch.zeros((bsz, horizon + 1, 6 + hand_fk.spec.dof), dtype=torch.float32, device=device)
    q_traj[:, :, :2] = root_xy_0[:, None, :] + cum_deltas
    q_traj[:, :, 2] = push_z[:, None]
    q_traj[:, :, 4] = float(np.pi)
    q_traj[:, :, 5] = yaw[:, None].to(device)
    q_traj[:, :, 6:] = finger_q[:, None, :].to(device)
    return q_traj


def compute_box_approach_xy(
    obj_pts_xy: np.ndarray,
    hand_fk: HandFK,
    theta: float,
    yaw: float,
    finger_q: np.ndarray,
    lat_offset: float,
    gap: float = 0.012,
    clearance: float = 0.008,
) -> np.ndarray:
    """Place the hand's front-most low particle `gap` meters behind the box along -u(theta)."""
    u = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
    v = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float32)
    box_center = obj_pts_xy.mean(axis=0)

    rel_box = obj_pts_xy - box_center[None, :]
    proj_u = rel_box @ u
    proj_v = rel_box @ v
    slice_mask = np.abs(proj_v - lat_offset) < 0.045
    back_u = float(proj_u[slice_mask].min() if np.any(slice_mask) else proj_u.min())

    yaw_t = torch.tensor([yaw], dtype=torch.float32, device=hand_fk.device)
    fq_t = torch.tensor(finger_q, dtype=torch.float32, device=hand_fk.device).unsqueeze(0)
    tip_offset_xy, push_z = compute_fingertip_offset_xy(hand_fk, yaw_t, fq_t, clearance=clearance)

    q_zero = torch.zeros((1, 6 + hand_fk.spec.dof), dtype=torch.float32, device=hand_fk.device)
    q_zero[0, 2] = push_z[0]
    q_zero[0, 4] = float(np.pi)
    q_zero[0, 5] = yaw_t[0]
    q_zero[0, 6:] = fq_t[0]
    with torch.no_grad():
        hand_pts = hand_fk.forward_actuated(q_zero)[0].cpu().numpy()
    min_z = float(hand_pts[:, 2].min())
    low_pts_xy = hand_pts[hand_pts[:, 2] <= (min_z + 0.045), :2]
    tip_c = tip_offset_xy[0].cpu().numpy()
    hand_forward_extent = float(((low_pts_xy - tip_c[None, :]) @ u).max())

    target_contact_xy = (
        box_center
        + (back_u - hand_forward_extent - gap) * u
        + lat_offset * v
    )
    return target_contact_xy.astype(np.float32)


def compute_box_approach_xy_batch(
    obj_pts_xy: np.ndarray,
    hand_fk: HandFK,
    thetas: np.ndarray,
    yaws: np.ndarray,
    finger_q: np.ndarray,
    lat_offsets: np.ndarray,
    gap: float = 0.012,
) -> np.ndarray:
    """Vectorised `compute_box_approach_xy` for B candidates with a single batched FK call.

    Numerically identical to calling the scalar version per candidate (see
    tests/test_mpc_pipeline.py) but ~B x faster, which is what makes 500x10 MPC tractable.
    Returns [B, 2] contact-cluster targets.
    """
    thetas = np.asarray(thetas, dtype=np.float32)
    B = thetas.shape[0]
    u = np.stack([np.cos(thetas), np.sin(thetas)], axis=-1)    # [B, 2]
    v = np.stack([-np.sin(thetas), np.cos(thetas)], axis=-1)   # [B, 2]
    box_center = obj_pts_xy.mean(axis=0)
    rel = obj_pts_xy - box_center[None, :]                      # [N, 2]
    proj_u = rel @ u.T                                          # [N, B]
    proj_v = rel @ v.T
    mask = np.abs(proj_v - lat_offsets[None, :]) < 0.045
    masked_min = np.where(mask, proj_u, np.inf).min(axis=0)
    back_u = np.where(mask.any(axis=0), masked_min, proj_u.min(axis=0))  # [B]

    q = torch.zeros((B, 6 + hand_fk.spec.dof), dtype=torch.float32, device=hand_fk.device)
    q[:, 4] = float(np.pi)
    q[:, 5] = torch.as_tensor(yaws, dtype=torch.float32, device=hand_fk.device)
    q[:, 6:] = torch.as_tensor(finger_q, dtype=torch.float32, device=hand_fk.device)
    with torch.no_grad():
        pts = hand_fk.forward_actuated(q).cpu().numpy()         # [B, Ne, 3]
    min_z = pts[:, :, 2].min(axis=1, keepdims=True)
    low = pts[:, :, 2] <= (min_z + 0.045)                       # [B, Ne]
    w = low[..., None].astype(np.float32)
    tip_c = (pts[:, :, :2] * w).sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)   # [B, 2]
    fwd = ((pts[:, :, :2] - tip_c[:, None, :]) * u[:, None, :]).sum(-1)        # [B, Ne]
    fwd = np.where(low, fwd, -np.inf).max(axis=1)                              # [B]

    target = box_center[None, :] + (back_u - fwd - gap)[:, None] * u + lat_offsets[:, None] * v
    return target.astype(np.float32)
