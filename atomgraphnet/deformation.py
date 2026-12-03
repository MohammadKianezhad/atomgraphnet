"""Load cases and deformation-gradient schedules."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import expm, logm


def load_case_gradient(case, max_increment, num_steps) -> np.ndarray:
    """Total deformation gradient of load case ``(i, j, k)``.

    The grid spans ``F_xx = 1 + i * dFxx / nxx``, ``F_yy = 1 + j * dFyy / nyy`` and
    ``F_xy = F_yx = k * dFxy / nxy`` (symmetric in-plane shear; ``F_zz = 1``).
    """
    (i, j, k), (dxx, dyy, dxy), (nxx, nyy, nxy) = case, max_increment, num_steps
    F = np.eye(3)
    F[0, 0] += i * dxx / nxx
    F[1, 1] += j * dyy / nyy
    F[0, 1] = F[1, 0] = k * dxy / nxy
    return F


def num_increments(F: np.ndarray, strain_per_increment: float = 5e-4) -> int:
    """Number of loading increments so that no component changes by more than the given amount."""
    largest = max(abs(F[0, 0] - 1), abs(F[1, 1] - 1), abs(F[0, 1]))
    return int(round(largest / strain_per_increment))


def increment_gradient(F: np.ndarray, n: int) -> np.ndarray:
    """Constant increment ``dF`` with ``dF**n = F`` (matrix root via the logarithm)."""
    return np.real(expm(logm(F) / n))


def decaying_increments(F: np.ndarray, n: int, decay: float = 0.99) -> list[np.ndarray]:
    """Split ``F`` into ``n`` increments whose size decays geometrically.

    Large early steps reach the interesting part of the loading path quickly, while late steps
    stay small enough to resolve defect nucleation.
    """
    weights = decay ** np.arange(n)
    weights /= weights.sum()
    L = np.real(logm(F))
    return [expm(w * L) for w in weights]


def accumulated_gradients(increments) -> list[np.ndarray]:
    """Total deformation gradient after each increment, starting with the identity."""
    out = [np.eye(3)]
    for dF in increments:
        out.append(dF @ out[-1])
    return out


def load_cases(num_steps, symmetric: bool = False):
    """All load cases on the grid, without the undeformed case."""
    ranges = [range(-n if symmetric else 0, n + 1) for n in num_steps]
    return [c for c in itertools.product(*ranges) if any(c)]
