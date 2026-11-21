"""Verify DPI-Net radius bounds, translation equivariance, and gradient descent."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from models.dpi_net import DPINet, WorldModelConfig
from models.graph_builder import build_radius_graph_batched
from models.losses import chamfer_distance, emd_distance


def test_radius_graph_bounds():
    torch.manual_seed(0)
    pos_obj = torch.randn(2, 100, 3) * 0.05
    pos_hand = torch.randn(2, 50, 3) * 0.05
    r_in, r_out = 0.04, 0.04
    edge_index, edge_attr = build_radius_graph_batched(pos_obj, pos_hand, r_in, r_out, max_num_neighbors=150)

    assert edge_index.shape[0] == 2
    assert edge_attr.shape[1] == 4
    # No self loops
    assert not torch.any(edge_index[0] == edge_index[1])
    # Normalized distance <= 1.0 + eps
    assert torch.all(edge_attr[:, 3] <= 1.0 + 1e-5)


def test_dpi_net_translation_equivariance():
    torch.manual_seed(0)
    cfg = WorldModelConfig(r_inner=0.04, r_outer=0.04, hidden_size=64, n_layers=3, prop_steps=3)
    model = DPINet(cfg)
    model.eval()

    pos_obj = torch.randn(3, 100, 3) * 0.05
    pos_hand = torch.randn(3, 50, 3) * 0.05
    action_hand = torch.randn(3, 50, 3) * 0.01
    shift = torch.tensor([[[1.25, -0.75, 0.40]]])

    with torch.no_grad():
        out1 = model.forward_step(pos_obj, pos_hand, action_hand)
        out2 = model.forward_step(pos_obj + shift, pos_hand + shift, action_hand)

    err = float(torch.max(torch.abs((out1 + shift) - out2)).item())
    assert err < 1e-5, f"Translation equivariance broken: max error {err}"


def test_cd_and_emd_zero_on_identical():
    pts = torch.randn(4, 100, 3)
    assert float(chamfer_distance(pts, pts).item()) < 1e-6
    assert float(emd_distance(pts, pts).item()) < 1e-6


def test_dpi_net_training_step_reduces_loss():
    torch.manual_seed(1)
    cfg = WorldModelConfig(r_inner=0.04, r_outer=0.04, hidden_size=64, n_layers=3, prop_steps=2)
    model = DPINet(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    pos_obj = torch.randn(4, 100, 3) * 0.04
    pos_hand = torch.randn(4, 50, 3) * 0.04
    hand_seq = torch.stack([pos_hand + 0.01 * t for t in range(4)], dim=1)
    target_seq = torch.stack([pos_obj + 0.005 * (t + 1) for t in range(3)], dim=1)

    losses = []
    for _ in range(12):
        opt.zero_grad()
        pred = model.rollout(pos_obj, hand_seq)
        loss = torch.nn.functional.mse_loss(pred, target_seq)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5, f"Loss did not decrease cleanly: {losses[0]} -> {losses[-1]}"
