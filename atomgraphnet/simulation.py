"""Reference MD trajectories with LAMMPS (requires the LAMMPS Python module).

A periodic fcc cell of the last element in ``elements`` (aluminium in the default
configuration) is relaxed (energy minimisation with box relaxation, then NPT at the
target temperature). Every load case then deforms the relaxed cell along its own path: the
total deformation gradient is split into equal increments (optionally decaying in size), each
increment is applied with ``fix deform`` under ``nvt/sllod`` at a fixed strain rate, and the
atoms are written after every increment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .deformation import decaying_increments, load_case_gradient, num_increments
from .geometry import deform_box
from .io import trajectory_dir


@dataclass
class MDConfig:
    potential: str = "Mishin-Ni-Al-2009.eam.alloy"
    elements: tuple = ("Ni", "Al")
    masses: tuple = (58.710, 26.982)
    lattice_constant: float = 4.0478
    cells: int = 10  # fcc unit cells per side
    temperature: float = 300.0
    timestep: float = 0.003  # ps
    relax_steps: int = 30000
    strain_rate: float = 0.002  # 1/ps
    strain_per_increment: float = 5e-4
    decay: float = 1.0
    seed: int = 4928459


_STRESS = [f"variable s{c} equal -c_P[{i}]/10000" for i, c in enumerate(("xx", "yy", "zz", "xy", "xz", "yz"), 1)]
_PRINT = 'print "${sxx} ${syy} ${szz} ${sxy} ${sxz} ${syz}"'
_DUMP = "id type xu yu zu"


def _lammps(log_file: str):
    from lammps import lammps

    return lammps(cmdargs=["-screen", "none", "-log", log_file])


def _potential(cfg: MDConfig) -> list[str]:
    return ["pair_style eam/alloy", f"pair_coeff * * {cfg.potential} {' '.join(cfg.elements)}"]


def relax(cfg: MDConfig, root: str) -> list[float]:
    """Build and equilibrate the cell. Writes ``root/dump.0.lammpstrj`` and ``root/relaxed.restart``.

    Returns the relaxed box ``[lx, ly, lz, xy, xz, yz]``.
    """
    os.makedirs(root, exist_ok=True)
    half = cfg.cells * cfg.lattice_constant / 2
    tdamp, pdamp = 10 * cfg.timestep, 1000 * cfg.timestep
    lmp = _lammps(os.path.join(root, "relax.log"))
    lmp.commands_list([
        "units metal", "dimension 3", "boundary p p p", "atom_style atomic",
        f"region box block {-half} {half} {-half} {half} {-half} {half} units box",
        f"create_box {len(cfg.elements)} box",
        "change_box all triclinic",
        *[f"mass {i} {m}" for i, m in enumerate(cfg.masses, 1)],
        f"lattice fcc {cfg.lattice_constant}",
        f"create_atoms {len(cfg.elements)} region box",
        *_potential(cfg),
        "min_style cg",
        "fix relax all box/relax aniso 0.0",
        "minimize 1e-10 1e-9 1000 1000",
        "unfix relax",
        "reset_timestep 0",
        f"velocity all create {cfg.temperature} {cfg.seed} mom yes rot yes dist gaussian",
        f"timestep {cfg.timestep}",
        "compute T all temp/com",
        "compute P all pressure T virial",
        *_STRESS,
        f"fix npt all npt temp {cfg.temperature} {cfg.temperature} {tdamp} iso 0.0 0.0 {pdamp}",
        "fix_modify npt temp T",
        f"run {cfg.relax_steps}",
        "unfix npt",
        f"{_PRINT} file {os.path.join(root, 'stress.0.dat')}",
        f"write_dump all custom {os.path.join(root, 'dump.0.lammpstrj')} {_DUMP}",
        f"write_restart {os.path.join(root, 'relaxed.restart')}",
    ])
    lo, hi, xy, yz, xz, _, _ = lmp.extract_box()
    lmp.close()
    return [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], xy, xz, yz]


def deform(cfg: MDConfig, root: str, case, max_increment, num_steps, box0) -> int:
    """Run one load case from the relaxed cell. Returns the number of increments written."""
    F = load_case_gradient(case, max_increment, num_steps)
    n = num_increments(F, cfg.strain_per_increment)
    if n == 0:
        return 0
    out = trajectory_dir(root, case)
    os.makedirs(out, exist_ok=True)
    lmp = _lammps(os.path.join(out, "deform.log"))
    lmp.commands_list([
        f"read_restart {os.path.join(root, 'relaxed.restart')}",
        *_potential(cfg),
        "compute T all temp/com",
        "compute P all pressure T virial",
        *_STRESS,
        "neigh_modify every 2 delay 10",
        f"fix nvt all nvt/sllod temp {cfg.temperature} {cfg.temperature} {10 * cfg.timestep}",
        "fix_modify nvt temp T",
    ])
    box = np.asarray(box0, dtype=float)
    size = np.mean(box[:3])
    stress_file = os.path.join(out, "stress.dat")
    for t, dF in enumerate(decaying_increments(F, n, cfg.decay), 1):
        new = deform_box(dF, box)
        d = new - box
        steps = max(int(round(np.max(np.abs(d / size)) / (cfg.strain_rate * cfg.timestep))), 1)
        lmp.commands_list([
            f"fix def all deform 1 x delta 0 {d[0]} y delta 0 {d[1]} z delta 0 {d[2]} "
            f"xy delta {d[3]} xz delta {d[4]} yz delta {d[5]} remap v flip no units box",
            f"run {steps}",
            "unfix def",
            f"{_PRINT} {'file' if t == 1 else 'append'} {stress_file}",
            f"write_dump all custom {os.path.join(out, f'dump.{t}.lammpstrj')} {_DUMP}",
        ])
        box = new
    lmp.close()
    return n
