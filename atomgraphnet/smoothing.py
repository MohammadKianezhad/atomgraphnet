"""Removing thermal noise from MD trajectories."""

from __future__ import annotations

import os
import shutil

import numpy as np

from .io import Snapshot, count_frames, frame_path, read_dump, trajectory_dir, write_dump


def path_weighted_moving_average(x: np.ndarray, window: int, power: float = 10.0) -> np.ndarray:
    """Smooth atom trajectories with weights that follow the path length.

    ``x`` has shape ``(num_atoms, num_frames, 3)``. For frame ``t`` every frame ``s`` in the
    window gets the weight ``(1 - d(t, s) / D) ** power``, where ``d`` is the distance travelled
    along the trajectory between ``t`` and ``s`` and ``D`` the total path length in the window.
    Thermal vibration is averaged out, but a sudden jump (for example a dislocation passing)
    stays sharp, because frames on the far side of the jump receive almost no weight.
    """
    num_atoms, num_frames, _ = x.shape
    half = window // 2
    out = np.empty_like(x)
    for t in range(num_frames):
        lo, hi = max(t - half, 0), min(t + half, num_frames - 1)
        frames = np.arange(lo, hi + 1)
        steps = np.linalg.norm(np.diff(x[:, frames], axis=1), axis=2)  # (N, len - 1)
        total = steps.sum(axis=1, keepdims=True)
        total[total == 0] = 1.0
        centre = t - lo
        weights = np.ones((num_atoms, len(frames)))
        if centre > 0:
            left = np.cumsum(steps[:, :centre][:, ::-1], axis=1) / total
            weights[:, :centre] = ((1 - left) ** power)[:, ::-1]
        if centre < len(frames) - 1:
            right = np.cumsum(steps[:, centre:], axis=1) / total
            weights[:, centre + 1:] = (1 - right) ** power
        out[:, t] = (x[:, frames] * weights[..., None]).sum(axis=1) / weights.sum(axis=1)[:, None]
    return out


def smooth_case(src_root: str, dst_root: str, case, window: int = 100, power: float = 10.0) -> int:
    """Smooth all frames of one load case (frame 0 included) and write them under ``dst_root``.

    Returns the number of frames written.
    """
    n = count_frames(trajectory_dir(src_root, case)) + 1
    snaps = [read_dump(frame_path(src_root, case, t)) for t in range(n)]
    smoothed = path_weighted_moving_average(np.stack([s.positions for s in snaps], axis=1), window, power)
    os.makedirs(dst_root, exist_ok=True)
    ref = os.path.join(dst_root, "dump.0.lammpstrj")
    if not os.path.exists(ref):
        shutil.copy(frame_path(src_root, None, 0), ref)
    for t, snap in enumerate(snaps):
        atoms = snap.atoms.copy()
        atoms[:, 2:5] = smoothed[:, t]
        write_dump(frame_path(dst_root, case, t) if t else
                   os.path.join(trajectory_dir(dst_root, case), "dump.0.lammpstrj"),
                   Snapshot(snap.step, snap.bounds, atoms))
    return n
