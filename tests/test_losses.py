import numpy as np
import torch

from atomgraphnet.geometry import edge_vectors, lattice_vectors, neighbor_edges
from atomgraphnet.losses import green_lagrange, local_deformation_gradient, strain_loss, weighted_mse


def test_homogeneous_deformation_is_recovered(fcc):
    pos, bounds = fcc
    a, b, c, _ = lattice_vectors(bounds)
    edges = neighbor_edges(pos, a, b, c, 3.5)
    r0 = edge_vectors(pos, edges, a, b, c)
    F = torch.tensor([[1.02, 0.01, 0.0], [0.01, 0.99, 0.0], [0.0, 0.0, 1.0]])
    F_hat, mask = local_deformation_gradient(r0, r0 @ F.T, edges[0], len(pos), reg=0.0)
    assert mask.all()
    torch.testing.assert_close(F_hat.float(), F.expand(len(pos), 3, 3), atol=1e-5, rtol=0)
    E = green_lagrange(F[None].double())[0]
    torch.testing.assert_close(green_lagrange(F_hat)[0], E, atol=1e-6, rtol=0)


def test_strain_loss_zero_for_exact_prediction(fcc):
    pos, bounds = fcc
    a, b, c, _ = lattice_vectors(bounds)
    edges = neighbor_edges(pos, a, b, c, 3.5)
    r0 = edge_vectors(pos, edges, a, b, c)
    u = 0.05 * torch.randn(len(pos), 3)
    assert strain_loss(u, u, r0, edges[0], edges[1]).item() < 1e-12
    assert strain_loss(u + 0.05 * torch.randn_like(u), u, r0, edges[0], edges[1]).item() > 0


def test_rigid_translation_has_no_strain(fcc):
    pos, bounds = fcc
    a, b, c, _ = lattice_vectors(bounds)
    edges = neighbor_edges(pos, a, b, c, 3.5)
    r0 = edge_vectors(pos, edges, a, b, c)
    zero = torch.zeros(len(pos), 3)
    shift = torch.tensor([0.3, -0.2, 0.1]).expand(len(pos), 3)
    assert strain_loss(shift, zero, r0, edges[0], edges[1]).item() < 1e-12


def test_weighted_mse_reduces_to_mse():
    pred, target = torch.randn(50, 3), torch.randn(50, 3)
    dom = torch.zeros(50, 3)
    dom[:, 0] = 1
    loss = weighted_mse(pred, target, dom, torch.tensor([20, 30]))
    torch.testing.assert_close(loss, torch.nn.functional.mse_loss(pred, target))


def test_weighted_mse_weights():
    pred, target = torch.zeros(4, 3), torch.ones(4, 3)
    target[0] = 2.0  # error 4 on the defect atom, 1 elsewhere
    dom = torch.tensor([[0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=torch.float32)
    loss = weighted_mse(pred, target, dom, torch.tensor([4]), class_weights=(1, 6, 6), frame_scale=0.0)
    assert np.isclose(loss.item(), (6 * 4 + 3 * 1) / 9)
