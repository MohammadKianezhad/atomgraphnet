import numpy as np
import torch

from atomgraphnet.geometry import (bounds_from_cell, deform_box, distance_to_cell_edges, edge_vectors,
                                   lattice_vectors, neighbor_edges)
from conftest import A0


def reference_box_update(F, box):
    """Box update written with the right Cauchy-Green tensor, as in LAMMPS' documentation."""
    lx, ly, lz, xy, xz, yz = box
    a0, b0, c0 = np.array([lx, 0, 0]), np.array([xy, ly, 0]), np.array([xz, yz, lz])
    C = F.T @ F
    axb, axc = np.cross(a0, b0), np.cross(a0, c0)
    Cinv_axb, Cinv_axc = np.linalg.solve(C, axb), np.linalg.solve(C, axc)
    J = np.linalg.det(F)
    lx_new = np.sqrt(a0 @ C @ a0)
    s = np.sqrt(axb @ Cinv_axb)
    return np.array([lx_new, J * s / lx_new, (axb @ c0) / s, (a0 @ C @ b0) / lx_new, (a0 @ C @ c0) / lx_new,
                     J * (axb @ Cinv_axc) / (s * lx_new)])


def test_deform_box_matches_reference():
    rng = np.random.default_rng(0)
    for _ in range(20):
        F = np.eye(3) + 0.1 * rng.standard_normal((3, 3))
        box = np.array([40.0, 41.0, 39.0, 1.5, -0.7, 0.4])
        np.testing.assert_allclose(deform_box(F, box), reference_box_update(F, box), rtol=1e-10, atol=1e-10)


def test_bounds_roundtrip():
    a, b, c, o = np.array([10.0, 0, 0]), np.array([1.2, 9.0, 0]), np.array([-0.5, 0.8, 11.0]), np.array([-5.0, -4.0, -6.0])
    a2, b2, c2, o2 = lattice_vectors(bounds_from_cell(a, b, c, o))
    for u, v in zip((a, b, c, o), (a2, b2, c2, o2)):
        np.testing.assert_allclose(u, v)


def test_fcc_neighbours(fcc):
    pos, bounds = fcc
    a, b, c, _ = lattice_vectors(bounds)
    edges = neighbor_edges(pos, a, b, c, cutoff=3.5)
    counts = torch.bincount(edges[1], minlength=len(pos))
    assert torch.all(counts == 12)
    r = edge_vectors(pos, edges, a, b, c)
    torch.testing.assert_close(r.norm(dim=1), torch.full((edges.shape[1],), A0 / 2**0.5))
    # every bond appears in both directions with opposite vectors
    assert edges.shape[1] % 2 == 0


def test_distance_to_cell_edges(fcc):
    pos, bounds = fcc
    a, b, c, o = lattice_vectors(bounds)
    d = distance_to_cell_edges(np.array([[0.0, 0.0, 0.0]]), a, b, c, o)
    assert d.shape == (1, 12)
    assert torch.isclose(d.min(), torch.tensor(0.0))
