"""Autoregressive rollout of a trained model along a loading path."""

from __future__ import annotations

import numpy as np
import torch

from .features import build_graph, centrosymmetry, csp_classes
from .geometry import lattice_vectors, neighbor_edges
from .io import Snapshot
from .model import AtomGraphNet
from .normalization import Standardizer


class Simulator:
    """Wraps a trained model: given the current atoms and the next cell, predict the next atoms."""

    def __init__(self, checkpoint: str, cutoff: float = 3.5, csp_thresholds=(0.25, 1.0), device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, ckpt = AtomGraphNet.load(checkpoint, map_location=self.device)
        self.model.to(self.device).eval()
        self.norm = Standardizer.from_state_dict(ckpt["normalizer"])
        self.cutoff = cutoff
        self.csp_thresholds = csp_thresholds

    @torch.no_grad()
    def step(self, pos, bounds, bounds_next, bounds_ref, F, edges) -> np.ndarray:
        a, b, c, _ = lattice_vectors(bounds)
        pos = torch.as_tensor(pos, dtype=torch.float32)
        csp = csp_classes(centrosymmetry(pos, a, b, c), self.csp_thresholds)
        g = self.norm.apply(build_graph(pos, edges, bounds, bounds_next, bounds_ref, F, csp)).to(self.device)
        u = self.norm.displacement(self.model(g).float())
        return (pos + u.cpu()).numpy()

    def rollout(self, reference: Snapshot, bounds_path, gradients, stride: int = 1) -> list[np.ndarray]:
        """Positions along the path, starting from ``reference``.

        ``bounds_path[t]`` is the cell after ``t`` increments (``bounds_path[0]`` the reference)
        and ``gradients[t]`` the accumulated deformation gradient. Every model step advances
        ``stride`` increments; predictions are fed back as the next input.
        """
        a, b, c, _ = lattice_vectors(reference.bounds)
        edges = neighbor_edges(reference.positions, a, b, c, self.cutoff)
        pos = reference.positions.astype(np.float32)
        frames = list(range(0, len(bounds_path), stride))
        out = [pos]
        for t, t_next in zip(frames[:-1], frames[1:]):
            pos = self.step(pos, bounds_path[t], bounds_path[t_next], reference.bounds, gradients[t], edges)
            out.append(pos)
        return out


def virial_stress(snapshot: Snapshot, potential: str, elements=("Ni", "Al"), masses=(58.710, 26.982),
                  temperature: float = 300.0, steps: int = 100, timestep: float = 0.003) -> np.ndarray:
    """Stress (GPa) of a predicted configuration from a short NVT run in LAMMPS.

    Returns ``[sxx, syy, szz, sxy, sxz, syz]``. Requires the LAMMPS Python module.
    """
    from lammps import lammps

    a, b, c, o = lattice_vectors(snapshot.bounds)
    lmp = lammps(cmdargs=["-screen", "none", "-log", "none"])
    try:
        lmp.commands_list([
            "units metal", "boundary p p p", "atom_style atomic",
            f"region box prism {o[0]} {o[0] + a[0]} {o[1]} {o[1] + b[1]} {o[2]} {o[2] + c[2]} "
            f"{b[0]} {c[0]} {c[1]} units box",
            f"create_box {len(elements)} box",
        ])
        types = snapshot.atoms[:, 1].astype(int)
        lmp.create_atoms(len(types), None, types.tolist(), snapshot.positions.flatten().tolist())
        for i, m in enumerate(masses, 1):
            lmp.command(f"mass {i} {m}")
        lmp.commands_list([
            "pair_style eam/alloy",
            f"pair_coeff * * {potential} {' '.join(elements)}",
            f"velocity all create {temperature} 4928459 mom yes rot yes dist gaussian",
            f"timestep {timestep}",
            "compute T all temp/com",
            "compute P all pressure T virial",
            f"fix nvt all nvt temp {temperature} {temperature} {10 * timestep}",
            "fix_modify nvt temp T",
            f"run {steps}",
        ])
        p = lmp.numpy.extract_compute("P", 0, 1)
        return -np.asarray(p[:6]) / 1e4
    finally:
        lmp.close()
