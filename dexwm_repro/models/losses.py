"""Exact particle point-cloud metrics and losses matching BoAi01/robopack & DexWM (arXiv:2511.01177v3)."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F


def mse_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error over paired point sets (shape [B, N, 3])."""
    return F.mse_loss(pred, target)


def chamfer_distance(
    pred: torch.Tensor, target: torch.Tensor, reduce_mean: bool = True
) -> torch.Tensor:
    """Bidirectional Euclidean Chamfer Distance matching BoAi01/robopack (units: meters).

    Args:
        pred: Predicted point clouds [B, M, 3].
        target: Target point clouds [B, N, 3].
        reduce_mean: If True return scalar mean over batch; else [B] per-sample values.
    """
    dists = torch.cdist(pred, target, p=2, compute_mode="donot_use_mm_for_euclid_dist")  # [B, M, N]
    d_pred_to_tgt = dists.min(dim=2).values.mean(dim=1)
    d_tgt_to_pred = dists.min(dim=1).values.mean(dim=1)
    cd = d_pred_to_tgt + d_tgt_to_pred
    return cd.mean() if reduce_mean else cd


def _solve_lap_single(cost_mat: np.ndarray) -> np.ndarray:
    _, col_ind = linear_sum_assignment(cost_mat)
    return col_ind


def emd_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
    reduce_mean: bool = True,
    num_workers: int = 4,
) -> torch.Tensor:
    """Exact Earth Mover's Distance via linear sum assignment (units: meters).

    Matches BoAi01/robopack EMDCPU: computes Euclidean assignment and evaluates
    differentiable L2 distance on GPU along the optimal matching.
    """
    assert pred.shape == target.shape, f"EMD requires equal particle counts, got {pred.shape} vs {target.shape}"
    bsz, n_pts, _ = pred.shape
    with torch.no_grad():
        cost_mats = (
            torch.cdist(pred, target, p=2, compute_mode="donot_use_mm_for_euclid_dist")
            .detach()
            .cpu()
            .numpy()
        )

    if bsz >= 32 and num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            assignments = list(pool.map(_solve_lap_single, [cost_mats[i] for i in range(bsz)]))
    else:
        assignments = [_solve_lap_single(cost_mats[i]) for i in range(bsz)]

    assign_t = torch.as_tensor(np.stack(assignments, axis=0), dtype=torch.long, device=pred.device)
    batch_idx = torch.arange(bsz, device=pred.device)[:, None]
    matched_target = target[batch_idx, assign_t]
    emd = torch.norm(pred - matched_target, dim=-1).mean(dim=-1)  # [B]
    return emd.mean() if reduce_mean else emd


def position_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = "mse",
    cd_weight: float = 1.0,
    emd_weight: float = 1.0,
) -> torch.Tensor:
    """Compute world-model training or evaluation loss."""
    if loss_type == "mse":
        return mse_distance(pred, target)
    if loss_type == "cd":
        return chamfer_distance(pred, target)
    if loss_type == "emd":
        return emd_distance(pred, target)
    if loss_type == "cd_emd":
        return cd_weight * chamfer_distance(pred, target) + emd_weight * emd_distance(pred, target)
    raise ValueError(f"Unsupported loss_type: {loss_type}")
