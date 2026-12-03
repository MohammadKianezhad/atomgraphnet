"""Graph construction: node, edge and target features for one loading increment."""

from __future__ import annotations

from itertools import combinations

import dgl
import numpy as np
import torch

from .geometry import distance_to_cell_edges, edge_vectors, image_shifts, lattice_vectors

NUM_CSP_CLASSES = 3
_PAIRS = torch.tensor(list(combinations(range(12), 2)))


def centrosymmetry(pos, a, b, c, num_neighbors: int = 12, chunk: int = 256) -> torch.Tensor:
    """Centrosymmetry parameter of Kelchner et al. (1998) for every atom.

    For the ``num_neighbors`` nearest neighbours (minimum image) all pair sums
    ``|r_i + r_j|^2`` are formed and the ``num_neighbors / 2`` smallest are added up.
    The value is zero in a perfect fcc lattice and grows near stacking faults, dislocation
    cores and free surfaces.
    """
    if num_neighbors != 12:
        raise NotImplementedError("only the fcc case (12 neighbours) is implemented")
    pos = torch.as_tensor(pos, dtype=torch.float32)
    images = (pos[:, None, :] + image_shifts(a, b, c)[None]).reshape(-1, 3)
    out = []
    for start in range(0, pos.shape[0], chunk):
        block = pos[start:start + chunk]
        rel = images[None] - block[:, None, :]  # (B, 27N, 3)
        dist = torch.linalg.norm(rel, dim=-1)
        idx = dist.topk(num_neighbors + 1, largest=False).indices[:, 1:]  # drop the atom itself
        r = torch.gather(rel, 1, idx[..., None].expand(-1, -1, 3))  # (B, 12, 3)
        w = (r[:, _PAIRS[:, 0]] + r[:, _PAIRS[:, 1]]).pow(2).sum(-1)  # (B, 66)
        out.append(w.sort(dim=1).values[:, : num_neighbors // 2].sum(1))
    return torch.cat(out)


def csp_classes(csp, thresholds=(0.25, 1.0)) -> torch.Tensor:
    """One-hot local-structure class from the centrosymmetry parameter.

    Class 0: crystalline (``csp <= t0``), class 1: distorted (``t0 < csp <= t1``),
    class 2: defect core or surface (``csp > t1``). The thresholds are in squared length
    units (Angstrom^2).
    """
    csp = torch.as_tensor(csp, dtype=torch.float32)
    t0, t1 = thresholds
    label = torch.zeros_like(csp, dtype=torch.long)
    label[csp > t0] = 1
    label[csp > t1] = 2
    return torch.nn.functional.one_hot(label, NUM_CSP_CLASSES).float()


def node_features(pos, bounds, bounds_next, bounds_ref, F, csp_onehot) -> torch.Tensor:
    """Per-atom input features.

    Columns: position (3), change of the distances to the 12 cell edges over the coming
    increment (12), the same change measured from the reference cell (12), the accumulated
    deformation gradient ``F_xx, F_yy, F_xy`` (3) and the CSP class (3, always last).
    """
    pos = torch.as_tensor(pos, dtype=torch.float32)
    d_now = distance_to_cell_edges(pos, *lattice_vectors(bounds))
    d_next = distance_to_cell_edges(pos, *lattice_vectors(bounds_next))
    d_ref = distance_to_cell_edges(pos, *lattice_vectors(bounds_ref))
    F = torch.tensor([F[0, 0], F[1, 1], F[0, 1]], dtype=torch.float32).expand(pos.shape[0], 3)
    return torch.cat([pos, d_next - d_now, d_next - d_ref, F, csp_onehot], dim=1)


def build_graph(pos, edges, bounds, bounds_next, bounds_ref, F, csp_onehot, target=None) -> dgl.DGLGraph:
    """DGL graph for one increment.

    ``ndata['x']`` node features, ``ndata['domain']`` the CSP class used for routing,
    ``ndata['y']`` displacement to the next frame (if given), ``edata['x']`` edge features ``[r, |r|]`` and ``edata['r']`` the raw neighbour vectors
    ``r = x_dst - x_src``, kept unnormalised for the strain loss.
    """
    a, b, c, _ = lattice_vectors(bounds)
    r = edge_vectors(pos, edges, a, b, c)
    g = dgl.graph((edges[0], edges[1]), num_nodes=len(pos))
    g.ndata["x"] = node_features(pos, bounds, bounds_next, bounds_ref, F, csp_onehot)
    g.ndata["domain"] = torch.as_tensor(csp_onehot, dtype=torch.float32)
    g.edata["x"] = torch.cat([r, r.norm(dim=1, keepdim=True)], dim=1)
    g.edata["r"] = r
    if target is not None:
        g.ndata["y"] = torch.as_tensor(np.asarray(target), dtype=torch.float32)
    return g
