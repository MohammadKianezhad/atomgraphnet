import numpy as np
import pytest
import torch

from atomgraphnet.geometry import bounds_from_cell

A0 = 4.05


def fcc_cell(n: int = 3, a: float = A0):
    """Positions and LAMMPS bounds of a periodic fcc cell with ``n`` unit cells per side."""
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    grid = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing="ij"), -1).reshape(-1, 3)
    pos = ((grid[:, None, :] + basis[None]) * a).reshape(-1, 3)
    L = n * a
    bounds = bounds_from_cell(np.array([L, 0, 0]), np.array([0, L, 0]), np.array([0, 0, L]), np.zeros(3))
    return pos, bounds


@pytest.fixture
def fcc():
    torch.manual_seed(0)
    return fcc_cell()
