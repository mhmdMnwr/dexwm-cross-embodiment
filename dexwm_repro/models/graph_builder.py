"""Batched radius-graph builder for particle-based cross-embodiment world models.

Follows BoAi01/robopack connect_edges_batched and Section III-C / IV-A of arXiv:2511.01177v3:
- Vertices O_t = [X_t^(o), X_t^(e)]
- Intra-group edges (object-object and hand-hand) within r_inner
- Inter-group edges (object <-> hand) within r_outer
- Relative displacement edge features normalized by radius (translation equivariance)
"""

from typing import Tuple
import torch


def build_radius_graph_batched(
    pos_obj: torch.Tensor,
    pos_hand: torch.Tensor,
    r_inner: float,
    r_outer: float,
    max_num_neighbors: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct batched PyG edge_index and edge_attr without external C++ extensions.

    Args:
        pos_obj: Object particle coordinates [B, N_o, 3].
        pos_hand: Hand particle coordinates [B, N_e, 3].
        r_inner: Intra-group connection radius in meters.
        r_outer: Inter-group connection radius in meters.
        max_num_neighbors: Optional cap per node per group pair.

    Returns:
        edge_index: [2, E] with [receiver_idx, sender_idx] in PyG MessagePassing convention.
        edge_attr: [E, 4] containing normalized (pos_sender - pos_receiver) / r and ||.|| / r.
    """
    bsz, n_o, dim = pos_obj.shape
    _, n_e, _ = pos_hand.shape
    assert dim == 3 and pos_hand.shape == (bsz, n_e, 3)

    n_total = n_o + n_e
    all_pos = torch.cat([pos_obj, pos_hand], dim=1)  # [B, N, 3]
    device = all_pos.device

    # Pairwise Euclidean distance matrix per graph in the batch: [B, N, N]
    dists = torch.cdist(all_pos, all_pos, p=2)

    # Group mask: 0 for object, 1 for hand
    group_ids = torch.cat(
        [
            torch.zeros(n_o, dtype=torch.long, device=device),
            torch.ones(n_e, dtype=torch.long, device=device),
        ],
        dim=0,
    )
    same_group = group_ids[:, None] == group_ids[None, :]  # [N, N]
    radius_mat = torch.where(
        same_group,
        torch.full((n_total, n_total), r_inner, device=device, dtype=all_pos.dtype),
        torch.full((n_total, n_total), r_outer, device=device, dtype=all_pos.dtype),
    )

    # Exclude self-loops, keep directed edges (receiver i, sender j) within radius
    eye = torch.eye(n_total, dtype=torch.bool, device=device)[None, :, :]
    adj = (dists <= radius_mat[None, :, :]) & (~eye)

    if max_num_neighbors > 0 and max_num_neighbors < n_total:
        # Keep closest max_num_neighbors per receiver node if degree exceeds cap
        masked_dists = torch.where(adj, dists, torch.full_like(dists, float("inf")))
        topk_vals, topk_idx = torch.topk(
            masked_dists, k=min(max_num_neighbors, n_total), dim=-1, largest=False
        )
        valid = torch.isfinite(topk_vals)
        b_idx, recv_local, _ = torch.nonzero(valid, as_tuple=True)
        send_local = topk_idx[valid]
    else:
        b_idx, recv_local, send_local = torch.nonzero(adj, as_tuple=True)

    if b_idx.numel() == 0:
        return (
            torch.zeros((2, 0), dtype=torch.long, device=device),
            torch.zeros((0, 4), dtype=all_pos.dtype, device=device),
        )

    offset = b_idx * n_total
    recv_global = recv_local + offset
    send_global = send_local + offset

    edge_index = torch.stack([recv_global, send_global], dim=0)

    # Normalize edge displacement by the corresponding edge radius (r_inner or r_outer)
    flat_pos = all_pos.reshape(bsz * n_total, 3)
    disp = flat_pos[send_global] - flat_pos[recv_global]  # [E, 3]
    edge_r = radius_mat[recv_local, send_local].unsqueeze(-1)  # [E, 1]
    disp_norm = disp / edge_r
    dist_norm = torch.norm(disp_norm, dim=-1, keepdim=True)
    edge_attr = torch.cat([disp_norm, dist_norm], dim=-1)  # [E, 4]

    return edge_index, edge_attr
