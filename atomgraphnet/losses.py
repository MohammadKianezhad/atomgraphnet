"""Training losses."""

from __future__ import annotations

import torch
from torch import Tensor


def weighted_mse(pred: Tensor, target: Tensor, domain: Tensor, nodes_per_graph: Tensor,
                 class_weights=(1.0, 6.0, 6.0), frame_scale: float = 2.0) -> Tensor:
    """Mean squared error with more weight on atoms and frames where plasticity happens.

    Every atom is weighted by ``class_weights[c]`` of its structure class ``c``. Every
    graph (one frame) is further weighted by ``1 + frame_scale * f``, where ``f`` is the
    fraction of its atoms that are not in the crystalline class. Atoms near defects are rare
    but decide when the material yields, so a plain MSE under-trains them.
    """
    per_atom = (pred.float() - target.float()).pow(2).mean(dim=1)
    w_class = domain.float() @ torch.as_tensor(class_weights, dtype=torch.float32, device=pred.device)
    defect = domain[:, 1:].float().sum(1).clamp_max(1.0)
    graph_id = torch.repeat_interleave(torch.arange(len(nodes_per_graph), device=pred.device), nodes_per_graph)
    frac = torch.zeros(len(nodes_per_graph), device=pred.device).index_add_(0, graph_id, defect)
    frac = frac / nodes_per_graph.to(pred.device).float()
    w = w_class * (1.0 + frame_scale * frac)[graph_id]
    return (per_atom * w).sum() / w.sum().clamp_min(1e-12)


def local_deformation_gradient(r0: Tensor, r: Tensor, src: Tensor, num_nodes: int, length_scale: float = 2.0,
                               reg: float = 1e-6, det_eps: float = 1e-12) -> tuple[Tensor, Tensor]:
    """Least-squares deformation gradient of every atom's neighbourhood.

    Finds ``F_i`` minimising ``sum_j w_ij |r_ij - F_i r0_ij|^2`` with Gaussian weights
    ``w_ij = exp(-|r0_ij|^2 / length_scale^2)``: ``F_i = A_i B_i^-1`` with
    ``A_i = sum_j w_ij r_ij r0_ij^T`` and ``B_i = sum_j w_ij r0_ij r0_ij^T + reg I``.
    Returns ``F`` with shape ``(N, 3, 3)`` and a mask of atoms with a well-conditioned ``B``.
    """
    r0, r = r0.double(), r.double()
    w = torch.exp(-(r0**2).sum(1) / length_scale**2)
    A = torch.zeros(num_nodes, 3, 3, dtype=r0.dtype, device=r0.device)
    B = torch.zeros_like(A)
    A.index_add_(0, src, w[:, None, None] * r[:, :, None] * r0[:, None, :])
    B.index_add_(0, src, w[:, None, None] * r0[:, :, None] * r0[:, None, :])
    B = B + reg * torch.eye(3, dtype=B.dtype, device=B.device)
    mask = torch.linalg.det(B) > det_eps
    F = torch.linalg.solve(B.transpose(1, 2), A.transpose(1, 2)).transpose(1, 2)
    return F, mask


def green_lagrange(F: Tensor) -> Tensor:
    eye = torch.eye(3, dtype=F.dtype, device=F.device)
    return 0.5 * (F.transpose(1, 2) @ F - eye)


def strain_loss(u_pred: Tensor, u_true: Tensor, r0: Tensor, src: Tensor, dst: Tensor,
                length_scale: float = 2.0, reg: float = 1e-6, det_eps: float = 1e-12) -> Tensor:
    """MSE between the local Green-Lagrange strain of predicted and true displacements.

    ``r0`` are the current (minimum-image) bond vectors ``x_dst - x_src`` in Angstrom and
    ``u_*`` displacements in Angstrom. The term penalises predictions that get the average
    motion right but distort the local lattice.
    """
    n = u_true.shape[0]
    r_true = r0 + u_true[dst] - u_true[src]
    r_pred = r0 + u_pred[dst] - u_pred[src]
    E_true = green_lagrange(local_deformation_gradient(r0, r_true, src, n, length_scale, reg, det_eps)[0])
    F_pred, mask = local_deformation_gradient(r0, r_pred, src, n, length_scale, reg, det_eps)
    E_pred = green_lagrange(F_pred)
    if not mask.any():
        return u_pred.sum() * 0.0
    return (E_pred[mask] - E_true[mask]).pow(2).mean().float()
