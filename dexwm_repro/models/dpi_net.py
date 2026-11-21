"""DPI-Net world model adapted from BoAi01/robopack for embodiment-agnostic particle dynamics.

Implements Section III-C of "Scaling Cross-Embodiment World Models for Dexterous Manipulation":
- Node attributes: group one-hot (object vs. hand), object-centered local position offset,
  and particle displacement action a_t^P (Delta X_t^(e) on hand nodes, 0 on object nodes).
- Edge attributes: relative displacement & length normalized by radius.
- Multi-step hierarchical message passing (L propagation steps) with spatial locality and
  exact global translation equivariance.
- Dual prediction heads: SE(3) rigid body transformation for rigid objects + optional
  per-particle non-rigid displacement residual.
"""

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing

from models.graph_builder import build_radius_graph_batched


@dataclass
class WorldModelConfig:
    r_inner: float = 0.04
    r_outer: float = 0.04
    max_num_neighbors: int = 64
    hidden_size: int = 150
    n_layers: int = 3
    prop_steps: int = 3
    has_rigid_motion: bool = True
    rigid_only: bool = True
    euler_angle_bound: float = 30.0
    translation_bound: float = 0.05
    non_rigid_scale: float = 0.02


def build_mlp(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int, last_relu: bool = False) -> nn.Sequential:
    assert n_layers >= 2
    layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]
    for _ in range(n_layers - 2):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
    layers.append(nn.Linear(hidden_dim, out_dim))
    if last_relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def euler_to_rot_matrix(euler_angles: torch.Tensor) -> torch.Tensor:
    """Convert XYZ Euler angles [B, 3] to rotation matrices [B, 3, 3]."""
    roll, pitch, yaw = euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2]
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)

    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=1)


class DPINet(MessagePassing):
    """Deep Particle Interaction Network for cross-embodiment world modeling."""

    def __init__(self, cfg: WorldModelConfig):
        # MessagePassing with aggr="add" matches BoAi01/robopack DPI-Net (Eqn in Sec III-C)
        # Note: flow='source_to_target' uses edge_index[0]=target(receiver), edge_index[1]=source(sender)
        # Wait: PyG default flow is 'source_to_target' where edge_index[0]=source, edge_index[1]=target!
        # We explicitly set flow='target_to_source' OR order edge_index as [sender, receiver].
        # Here we pass edge_index=[sender, receiver] to PyG's default flow='source_to_target',
        # so x_j is sender (v_k) and x_i is receiver (u_k), and messages aggregate into receiver u_k.
        super().__init__(aggr="add", flow="source_to_target")
        self.cfg = cfg

        # Node features: group_onehot (2) + centered_offset_pos (3) + particle_action (3) = 8
        node_in_dim = 2 + 3 + 3
        edge_in_dim = 2 * node_in_dim + 4  # receiver + sender + edge_attr (disp_norm[3], dist_norm[1])
        h = cfg.hidden_size

        self.node_encoder = build_mlp(node_in_dim, h, h, cfg.n_layers, last_relu=True)
        self.edge_encoder = build_mlp(edge_in_dim, h, h, cfg.n_layers, last_relu=True)

        self.edge_propagator = nn.Sequential(nn.Linear(h * 3, h), nn.ReLU())
        self.node_propagator = nn.Sequential(nn.Linear(h * 2, h), nn.ReLU())

        self.rigid_predictor = build_mlp(h, h, 6, cfg.n_layers, last_relu=False)
        self.non_rigid_predictor = build_mlp(h, h, 3, cfg.n_layers, last_relu=False)

    def forward_step(
        self,
        pos_obj: torch.Tensor,
        pos_hand: torch.Tensor,
        action_hand: torch.Tensor,
    ) -> torch.Tensor:
        """Predict next object particle positions X_{t+1}^(o) given (X_t^(o), X_t^(e), a_t^P).

        Args:
            pos_obj: [B, N_o, 3] object particles at time t.
            pos_hand: [B, N_e, 3] hand particles at time t.
            action_hand: [B, N_e, 3] hand particle displacements X_{t+1}^(e) - X_t^(e).

        Returns:
            next_pos_obj: [B, N_o, 3] predicted object particles at time t+1.
        """
        bsz, n_o, _ = pos_obj.shape
        n_e = pos_hand.shape[1]
        n_total = n_o + n_e
        device = pos_obj.device
        dtype = pos_obj.dtype

        # Center each body separately for translation-invariant node geometry
        obj_center = pos_obj.mean(dim=1, keepdim=True)
        hand_center = pos_hand.mean(dim=1, keepdim=True)
        obj_offset = pos_obj - obj_center
        hand_offset = pos_hand - hand_center
        offset_all = torch.cat([obj_offset, hand_offset], dim=1)  # [B, N, 3]

        # Group one-hot attributes: [1, 0] for object, [0, 1] for robot hand
        group_feat = torch.zeros((bsz, n_total, 2), device=device, dtype=dtype)
        group_feat[:, :n_o, 0] = 1.0
        group_feat[:, n_o:, 1] = 1.0

        # Action feature: 0 for object nodes, displacement field for hand nodes
        action_obj = torch.zeros((bsz, n_o, 3), device=device, dtype=dtype)
        action_all = torch.cat([action_obj, action_hand], dim=1)

        node_input = torch.cat([group_feat, offset_all, action_all], dim=-1).reshape(bsz * n_total, 8)
        node_encode = self.node_encoder(node_input)  # [B*N, H]

        # Build radius graph: edge_index returned as [recv, send]; flip to [send, recv] for PyG source_to_target
        edge_recv_send, edge_attr = build_radius_graph_batched(
            pos_obj,
            pos_hand,
            r_inner=self.cfg.r_inner,
            r_outer=self.cfg.r_outer,
            max_num_neighbors=self.cfg.max_num_neighbors,
        )
        edge_index = edge_recv_send[[1, 0], :]  # [2, E] = [source(sender), target(receiver)]

        if edge_index.numel() > 0:
            send_feat = node_input[edge_index[0]]
            recv_feat = node_input[edge_index[1]]
            edge_in = torch.cat([recv_feat, send_feat, edge_attr], dim=-1)
            edge_encode = self.edge_encoder(edge_in)
        else:
            edge_encode = torch.zeros((0, self.cfg.hidden_size), device=device, dtype=dtype)

        # Multi-step propagation (Section III-C)
        # Initialize hidden node states h_i^0 = 0 (or node_encode; matches RoboPack residual from node_encode)
        #
        # Message m_ij = ReLU(W [e_ij, h_i, h_j] + b) is computed in factored form:
        #   W [e, h_i, h_j] = W_e e + W_r h_i + W_s h_j
        # W_e e is constant across propagation steps (computed once), and W_r h / W_s h are computed per
        # NODE then gathered per edge. Identical result to the concatenated Linear (same parameters,
        # same checkpoints) but avoids a (3H x H) matmul over every edge at every step (~10x fewer FLOPs).
        h_node = node_encode
        n_nodes = h_node.shape[0]
        if edge_index.numel() > 0:
            send_idx, recv_idx = edge_index[0], edge_index[1]
            lin = self.edge_propagator[0]
            hdim = self.cfg.hidden_size
            w_e, w_r, w_s = lin.weight[:, :hdim], lin.weight[:, hdim:2 * hdim], lin.weight[:, 2 * hdim:]
            edge_term = torch.nn.functional.linear(edge_encode, w_e, lin.bias)  # [E, H], fixed over steps
        for _ in range(self.cfg.prop_steps):
            if edge_index.numel() > 0:
                node_r = h_node @ w_r.t()  # receiver contribution, per node
                node_s = h_node @ w_s.t()  # sender contribution, per node
                msg = torch.relu(edge_term + node_r[recv_idx] + node_s[send_idx])
                agg_msg = torch.zeros((n_nodes, hdim), device=device, dtype=msg.dtype).index_add_(0, recv_idx, msg)
            else:
                agg_msg = torch.zeros_like(h_node)
            h_node = self.node_propagator(torch.cat([node_encode, agg_msg], dim=-1))

        # Decode object particle motion
        h_obj = h_node.view(bsz, n_total, -1)[:, :n_o, :]
        delta_pos = torch.zeros_like(pos_obj)

        if self.cfg.has_rigid_motion:
            obj_global = h_obj.mean(dim=1)  # [B, H]
            rigid_params = self.rigid_predictor(obj_global)  # [B, 6]
            euler = torch.tanh(rigid_params[:, :3]) * (self.cfg.euler_angle_bound * np.pi / 180.0)
            rot_mat = euler_to_rot_matrix(euler)  # [B, 3, 3]
            trans = torch.tanh(rigid_params[:, 3:]) * self.cfg.translation_bound  # [B, 3]
            rotated_offset = torch.bmm(obj_offset, rot_mat.transpose(1, 2))
            delta_rigid = (rotated_offset - obj_offset) + trans[:, None, :]
            delta_pos = delta_pos + delta_rigid

        if not self.cfg.rigid_only:
            delta_non_rigid = torch.tanh(self.non_rigid_predictor(h_obj)) * self.cfg.non_rigid_scale
            delta_pos = delta_pos + delta_non_rigid

        return pos_obj + delta_pos

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.edge_propagator(torch.cat([edge_attr, x_i, x_j], dim=-1))

    def rollout(
        self,
        init_pos_obj: torch.Tensor,
        pos_hand_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Autoregressive multi-step rollout over horizon H.

        Args:
            init_pos_obj: [B, N_o, 3] initial object particles at t=0.
            pos_hand_seq: [B, H+1, N_e, 3] hand particle trajectory from t=0..H.

        Returns:
            pred_obj_seq: [B, H, N_o, 3] predicted object particles at t=1..H.
        """
        horizon = pos_hand_seq.shape[1] - 1
        curr_obj = init_pos_obj
        preds = []
        for t in range(horizon):
            pos_hand_t = pos_hand_seq[:, t]
            action_hand_t = pos_hand_seq[:, t + 1] - pos_hand_t
            curr_obj = self.forward_step(curr_obj, pos_hand_t, action_hand_t)
            preds.append(curr_obj)
        return torch.stack(preds, dim=1)
