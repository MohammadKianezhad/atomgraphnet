"""Reading and writing LAMMPS dump files."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Snapshot:
    """One frame of a LAMMPS ``custom`` dump, with atoms sorted by id."""

    step: int
    bounds: np.ndarray  # (3, 3) triclinic bounds as written in the header
    atoms: np.ndarray  # (N, C) columns: id type x y z [...]

    @property
    def positions(self) -> np.ndarray:
        return self.atoms[:, 2:5]

    @property
    def num_atoms(self) -> int:
        return self.atoms.shape[0]


def read_dump(path: str) -> Snapshot:
    with open(path) as f:
        lines = f.readlines()
    step = int(lines[1])
    bounds = np.array([[float(v) for v in line.split()] for line in lines[5:8]])
    if bounds.shape[1] == 2:  # orthogonal box: add zero tilt factors
        bounds = np.hstack([bounds, np.zeros((3, 1))])
    atoms = np.loadtxt(lines[9:], ndmin=2)
    return Snapshot(step=step, bounds=bounds, atoms=atoms[np.argsort(atoms[:, 0])])


def write_dump(path: str, snapshot: Snapshot) -> None:
    """Write ``id type x y z ...`` columns in LAMMPS ``custom`` format."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    extra = snapshot.atoms.shape[1] - 5
    names = "id type x y z" + "".join(f" c{i}" for i in range(extra))
    with open(path, "w") as f:
        f.write(f"ITEM: TIMESTEP\n{snapshot.step}\n")
        f.write(f"ITEM: NUMBER OF ATOMS\n{snapshot.num_atoms}\n")
        f.write("ITEM: BOX BOUNDS xy xz yz pp pp pp\n")
        for row in snapshot.bounds:
            f.write(" ".join(f"{v:.16e}" for v in row) + "\n")
        f.write(f"ITEM: ATOMS {names}\n")
        for row in snapshot.atoms:
            f.write(f"{int(row[0])} {int(row[1])} " + " ".join(f"{v:.6f}" for v in row[2:]) + "\n")


def trajectory_dir(root: str, case) -> str:
    """Folder of one load case ``(i, j, k)``: ``root/X{i}/Y{j}/XY{k}``."""
    i, j, k = case
    return os.path.join(root, f"X{i}", f"Y{j}", f"XY{k}")


def count_frames(folder: str) -> int:
    """Number of loading increments stored in a load-case folder (frame 0 not counted)."""
    names = [n for n in os.listdir(folder) if n.startswith("dump.") and n.endswith(".lammpstrj")]
    return sum(1 for n in names if n != "dump.0.lammpstrj")


def frame_path(root: str, case, frame: int) -> str:
    """Path of a frame of a load case.

    Frame ``0`` is the relaxed reference cell ``root/dump.0.lammpstrj`` shared by all load
    cases, unless the case folder holds its own (smoothed) copy.
    """
    if case is not None:
        path = os.path.join(trajectory_dir(root, case), f"dump.{frame}.lammpstrj")
        if frame > 0 or os.path.exists(path):
            return path
    return os.path.join(root, "dump.0.lammpstrj")
