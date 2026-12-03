"""Load cases and deformation-gradient schedules."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import expm, logm


def load_case_gradient(case, max_increment, num_steps) -> np.ndarray:
    """Total deformation gradient of load case ``(i, j, k)``.

    The grid spans ``F_xx = 1 + i * dFxx / nxx``, ``F_yy = 1 + j * dFyy / nyy`` and
    ``F_xy = k * dFxy / nxy`` (simple shear: ``x`` moves with ``y``, ``F_yx = 0``; ``F_zz = 1``).
    """
    (i, j, k), (dxx, dyy, dxy), (nxx, nyy, nxy) = case, max_increment, num_steps
    F = np.eye(3)
    F[0, 0] += i * dxx / nxx
    F[1, 1] += j * dyy / nyy
    F[0, 1] = k * dxy / nxy
    return F


def num_increments(F: np.ndarray, strain_per_increment: float = 5e-4) -> int:
    """Number of loading increments so that no component changes by more than the given amount."""
    largest = max(abs(F[0, 0] - 1), abs(F[1, 1] - 1), abs(F[0, 1]))
    return int(round(largest / strain_per_increment))


def increment_gradient(F: np.ndarray, n: int) -> np.ndarray:
    """Constant increment ``dF`` with ``dF**n = F`` (matrix root via the logarithm)."""
    return np.real(expm(logm(F) / n))


def decaying_increments(F: np.ndarray, n: int, decay: float = 1.0) -> list[np.ndarray]:
    """Split ``F`` into ``n`` increments whose logarithmic size scales as ``decay**t``.

    ``decay = 1`` gives ``n`` equal increments ``dF = F**(1/n)``, the schedule of the reference
    data. ``decay < 1`` makes early steps larger and late steps smaller, so that the end of the
    path, where defects nucleate, is resolved more finely.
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


def load_cases(num_steps, symmetric=False):
    """All load cases on the grid, without the undeformed case.

    ``symmetric`` (one flag, or one per component) adds the negative indices: compression for
    ``i, j`` and negative shear for ``k``.
    """
    flags = symmetric if isinstance(symmetric, (list, tuple)) else [symmetric] * len(num_steps)
    ranges = [range(-n if s else 0, n + 1) for n, s in zip(num_steps, flags)]
    return [c for c in itertools.product(*ranges) if any(c)]
