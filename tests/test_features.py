import numpy as np
import torch

from atomgraphnet.features import build_graph, centrosymmetry, csp_classes
from atomgraphnet.geometry import lattice_vectors, neighbor_edges


def test_csp_zero_in_perfect_fcc(fcc):
    pos, bounds = fcc
    a, b, c, _ = lattice_vectors(bounds)
    csp = centrosymmetry(pos, a, b, c)
    assert torch.allclose(csp, torch.zeros_like(csp), atol=1e-4)


def test_csp_detects_displaced_atom(fcc):
    pos, bounds = fcc
    pos = pos.copy()
    pos[0] += [0.4, 0.1, 0.0]
    a, b, c, _ = lattice_vectors(bounds)
    csp = centrosymmetry(pos, a, b, c)
    assert csp[0] > 0.25
    assert (csp > 1e-3).sum() > 1  # the neighbours see it as well


def test_csp_classes():
    onehot = csp_classes(torch.tensor([0.0, 0.25, 0.5, 1.0, 3.0]))
    assert onehot.argmax(1).tolist() == [0, 0, 1, 1, 2]


def test_build_graph(fcc):
    pos, bounds = fcc
    a, b, c, _ = lattice_vectors(bounds)
    edges = neighbor_edges(pos, a, b, c, 3.5)
    csp = csp_classes(centrosymmetry(pos, a, b, c))
    target = np.zeros_like(pos)
    g = build_graph(pos, edges, bounds, bounds, bounds, np.eye(3), csp, target)
    assert g.ndata["x"].shape == (len(pos), 33)
    assert g.edata["x"].shape == (edges.shape[1], 4)
    assert torch.equal(g.ndata["x"][:, -3:], g.ndata["domain"])
