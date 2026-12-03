"""Periodic-cell geometry for triclinic LAMMPS boxes."""

from __future__ import annotations

import numpy as np
import torch

# Pairs of cell corners that form the 12 edges of the simulation box.
_EDGE_START = (0, 1, 3, 2, 2, 7, 6, 6, 5, 4, 0, 4)
_EDGE_END = (1, 3, 2, 0, 7, 6, 3, 5, 1, 7, 4, 5)


def lattice_vectors(bounds: np.ndarray):
    """Cell vectors and origin from LAMMPS dump bounds.

    ``bounds`` is the 3x3 block of a triclinic dump header:
    ``[[xlo_bound, xhi_bound, xy], [ylo_bound, yhi_bound, xz], [zlo_bound, zhi_bound, yz]]``.
    Returns ``(a, b, c, origin)``.
    """
    bounds = np.asarray(bounds, dtype=float)
    xy, xz, yz = bounds[0, 2], bounds[1, 2], bounds[2, 2]
    xlo = bounds[0, 0] - min(0.0, xy, xz, xy + xz)
    xhi = bounds[0, 1] - max(0.0, xy, xz, xy + xz)
    ylo = bounds[1, 0] - min(0.0, yz)
    yhi = bounds[1, 1] - max(0.0, yz)
    zlo, zhi = bounds[2, 0], bounds[2, 1]
    a = np.array([xhi - xlo, 0.0, 0.0])
    b = np.array([xy, yhi - ylo, 0.0])
    c = np.array([xz, yz, zhi - zlo])
    return a, b, c, np.array([xlo, ylo, zlo])


def bounds_from_cell(a, b, c, origin) -> np.ndarray:
    """Inverse of :func:`lattice_vectors`."""
    xy, xz, yz = b[0], c[0], c[1]
    xlo, ylo, zlo = origin
    xhi, yhi, zhi = xlo + a[0], ylo + b[1], zlo + c[2]
    return np.array(
        [
            [xlo + min(0.0, xy, xz, xy + xz), xhi + max(0.0, xy, xz, xy + xz), xy],
            [ylo + min(0.0, yz), yhi + max(0.0, yz), xz],
            [zlo, zhi, yz],
        ]
    )


def image_shifts(a, b, c) -> torch.Tensor:
    """The 27 translations ``i*a + j*b + k*c`` with ``i, j, k`` in {-1, 0, 1}."""
    cell = torch.as_tensor(np.stack([a, b, c]), dtype=torch.float32)
    idx = torch.cartesian_prod(*(torch.tensor([-1.0, 0.0, 1.0]),) * 3)
    return idx @ cell


def neighbor_edges(pos, a, b, c, cutoff: float, chunk: int = 512) -> torch.Tensor:
    """Directed edges between atoms closer than ``cutoff`` (minimum image).

    Returns a ``(2, E)`` tensor of ``(source, destination)`` indices.
    """
    pos = torch.as_tensor(pos, dtype=torch.float32)
    images = pos[:, None, :] + image_shifts(a, b, c)[None]  # (N, 27, 3)
    src, dst = [], []
    for start in range(0, pos.shape[0], chunk):
        block = pos[start:start + chunk]
        d = torch.linalg.norm(block[:, None, None, :] - images[None], dim=-1).amin(dim=-1)
        i, j = torch.nonzero((d <= cutoff) & (d > 0), as_tuple=True)
        dst.append(i + start)
        src.append(j)
    return torch.stack([torch.cat(src), torch.cat(dst)])


def edge_vectors(pos, edges, a, b, c) -> torch.Tensor:
    """Minimum-image vectors ``x_dst - x_src`` for each edge, shape ``(E, 3)``."""
    pos = torch.as_tensor(pos, dtype=torch.float32)
    src, dst = edges
    diff = pos[dst][:, None, :] - (pos[src][:, None, :] + image_shifts(a, b, c)[None])
    best = torch.linalg.norm(diff, dim=-1).argmin(dim=1)
    return diff[torch.arange(diff.shape[0]), best]


def cell_corners(a, b, c, origin) -> torch.Tensor:
    o = np.asarray(origin, dtype=float)
    corners = [o, o + a, o + b, o + a + b, o + c, o + c + a, o + c + a + b, o + c + b]
    return torch.as_tensor(np.stack(corners), dtype=torch.float32)


def distance_to_cell_edges(pos, a, b, c, origin) -> torch.Tensor:
    """Distance from every atom to the line through each of the 12 cell edges, ``(N, 12)``."""
    pos = torch.as_tensor(pos, dtype=torch.float32)
    corners = cell_corners(a, b, c, origin)
    start = corners[list(_EDGE_START)]
    end = corners[list(_EDGE_END)]
    direction = start - end
    rel = pos[:, None, :] - end[None]
    cross = torch.linalg.cross(direction[None].expand_as(rel), rel, dim=-1)
    return torch.linalg.norm(cross, dim=-1) / torch.linalg.norm(direction, dim=-1)


def deform_box(F: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Apply a deformation gradient to a LAMMPS box ``[lx, ly, lz, xy, xz, yz]``.

    Keeps the cell in LAMMPS' restricted triclinic form (``a`` along x, ``b`` in the xy plane).
    """
    lx, ly, lz, xy, xz, yz = box
    cell = np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]])
    a, b, c = (np.asarray(F) @ cell.T).T
    lx_new = np.linalg.norm(a)
    xy_new = b @ a / lx_new
    ly_new = np.sqrt(b @ b - xy_new**2)
    xz_new = c @ a / lx_new
    yz_new = (b @ c - xy_new * xz_new) / ly_new
    lz_new = np.sqrt(c @ c - xz_new**2 - yz_new**2)
    return np.array([lx_new, ly_new, lz_new, xy_new, xz_new, yz_new])
