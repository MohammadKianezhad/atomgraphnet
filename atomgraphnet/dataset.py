"""Training samples from MD trajectories.

A sample is one transition ``frame t -> frame t + s`` of one load case, with a random stride
``s``. Visiting a trajectory with random strides exposes the network to the range of step sizes
it meets during rollout. Trajectories are walked several times; the stretch around a plasticity
event (dislocation nucleation, void growth) is walked many more times than the elastic part,
because events are short but decide the stress response.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import dgl
import numpy as np
import torch

from .deformation import accumulated_gradients, decaying_increments, load_case_gradient, num_increments
from .features import build_graph, centrosymmetry, csp_classes
from .geometry import lattice_vectors, neighbor_edges
from .io import count_frames, frame_path, read_dump, trajectory_dir


@dataclass
class SamplingConfig:
    cutoff: float = 3.5
    min_stride: int = 3
    max_stride: int = 10
    passes_elastic: int = 2
    passes_event: int = 45
    event_margin: int = 9
    noise_std: float = 0.0
    csp_thresholds: tuple = (0.25, 1.0)
    decay: float = 0.99
    strain_per_increment: float = 5e-4


def random_frames(start: int, end: int, min_stride: int, max_stride: int, rng) -> list[int]:
    """Frames ``start = t0 < t1 < ... < end`` with strides drawn from ``[min_stride, max_stride)``."""
    frames = [start]
    while True:
        nxt = frames[-1] + int(rng.integers(min_stride, max_stride))
        if nxt >= end:
            return frames
        frames.append(nxt)


def defect_label(path: str, void_threshold: float = 5.0) -> int:
    """0: perfect crystal, 1: dislocations, 2: dislocations and voids (requires OVITO).

    Dislocations are found with the dislocation extraction algorithm and voids with an
    alpha-shape surface mesh (probe radius 4 Angstrom).
    """
    from ovito.io import import_file
    from ovito.modifiers import ConstructSurfaceModifier, DislocationAnalysisModifier

    pipeline = import_file(path)
    pipeline.modifiers.append(ConstructSurfaceModifier(
        method=ConstructSurfaceModifier.Method.AlphaShape, radius=4, smoothing_level=12, identify_regions=True))
    dxa = DislocationAnalysisModifier()
    dxa.input_crystal_structure = DislocationAnalysisModifier.Lattice.FCC
    pipeline.modifiers.append(dxa)
    data = pipeline.compute()
    void = data.cell.volume - data.attributes["ConstructSurfaceMesh.filled_volume"]
    dislocations = data.attributes["DislocationAnalysis.total_line_length"] > 0
    if not dislocations:
        return 0
    return 2 if void > void_threshold else 1


def event_windows(labels: np.ndarray, margin: int):
    """First and last frame of the dislocation window and the first frame with voids."""
    n = len(labels)
    disl = np.zeros(n, bool)
    void = np.zeros(n, bool)
    for t, lab in enumerate(labels):
        lo, hi = max(t - margin, 0), min(t + margin, n)
        if lab == 1:
            disl[lo:hi] = True
        elif lab == 2:
            void[lo:hi] = True
    d = np.flatnonzero(disl)
    v = np.flatnonzero(void)
    return (int(d[0]), int(d[-1])) if d.size else None, (int(v[0]) if v.size else None)


class TrajectorySampler:
    """Turns the frames of one load case into graphs."""

    def __init__(self, root: str, cfg: SamplingConfig, max_increment, num_steps, seed: int = 0):
        self.root, self.cfg = root, cfg
        self.max_increment, self.num_steps = max_increment, num_steps
        self.rng = np.random.default_rng(seed)
        self.reference = read_dump(frame_path(root, None, 0))
        a, b, c, _ = lattice_vectors(self.reference.bounds)
        self.edges = neighbor_edges(self.reference.positions, a, b, c, cfg.cutoff)

    def gradients(self, case) -> list[np.ndarray]:
        F = load_case_gradient(case, self.max_increment, self.num_steps)
        n = num_increments(F, self.cfg.strain_per_increment)
        return accumulated_gradients(decaying_increments(F, n, self.cfg.decay))

    def sample(self, case, t: int, t_next: int, F_t: np.ndarray, cache: dict, noise=None) -> dgl.DGLGraph:
        cur = cache.setdefault(t, read_dump(frame_path(self.root, case, t)))
        nxt = cache.setdefault(t_next, read_dump(frame_path(self.root, case, t_next)))
        pos = torch.as_tensor(cur.positions, dtype=torch.float32)
        if noise is not None:
            pos = pos + torch.as_tensor(noise, dtype=torch.float32)
        a, b, c, _ = lattice_vectors(cur.bounds)
        csp = csp_classes(centrosymmetry(pos, a, b, c), self.cfg.csp_thresholds)
        target = torch.as_tensor(nxt.positions, dtype=torch.float32) - pos
        return build_graph(pos, self.edges, cur.bounds, nxt.bounds, self.reference.bounds, F_t, csp, target)

    def random_walk_noise(self, steps: int, num_atoms: int):
        """Perturbations of the inputs along one walk, ``(steps, N, 3)``, or ``None``.

        The perturbation is a random walk that starts at zero and reaches a standard deviation
        of ``noise_std`` at the end of the walk, mimicking the error a rollout accumulates.
        Targets are taken from the perturbed positions, so the network learns to pull a drifted
        configuration back towards the reference trajectory.
        """
        if self.cfg.noise_std <= 0 or steps == 0:
            return None
        inc = self.rng.standard_normal((steps, num_atoms, 3)) * self.cfg.noise_std / np.sqrt(steps + 1)
        return np.concatenate([np.zeros((1, num_atoms, 3)), np.cumsum(inc, axis=0)[:-1]])

    def walk(self, case, start: int, end: int, passes: int) -> list[dgl.DGLGraph]:
        grads = self.gradients(case)
        cache: dict = {}
        out = []
        for _ in range(passes):
            frames = random_frames(start, end, self.cfg.min_stride, self.cfg.max_stride, self.rng)
            noise = self.random_walk_noise(len(frames) - 1, len(self.reference.positions))
            for i, (t, t_next) in enumerate(zip(frames[:-1], frames[1:])):
                out.append(self.sample(case, t, t_next, grads[min(t, len(grads) - 1)], cache,
                                       None if noise is None else noise[i]))
        return out

    def case_samples(self, case, labels: np.ndarray | None = None) -> list[dgl.DGLGraph]:
        n = count_frames(trajectory_dir(self.root, case)) + 1  # frames 0..n-1
        if labels is None:
            return self.walk(case, 0, n, self.cfg.passes_elastic)
        disl, void_start = event_windows(labels, self.cfg.event_margin)
        end_event = void_start if void_start is not None else n
        quiet_end = disl[0] if disl else end_event
        samples = self.walk(case, 0, max(quiet_end, 1), self.cfg.passes_elastic)
        if disl:
            samples += self.walk(case, disl[0], end_event, self.cfg.passes_event)
        return samples


def build_dataset(root: str, out_dir: str, cases, cfg: SamplingConfig, max_increment, num_steps,
                  max_samples: int | None = None, chunk_size: int = 2000, detect_events: bool = True,
                  seed: int = 0) -> int:
    """Write samples of all ``cases`` to ``out_dir/chunk_XXXX.bin``. Returns the number of samples."""
    os.makedirs(out_dir, exist_ok=True)
    sampler = TrajectorySampler(root, cfg, max_increment, num_steps, seed)
    order = np.random.default_rng(seed).permutation(len(cases))
    buffer, total, chunk = [], 0, 0
    for idx in order:
        case = tuple(cases[idx])
        labels = None
        if detect_events:
            n = count_frames(trajectory_dir(root, case)) + 1
            labels = np.array([defect_label(frame_path(root, case, t)) for t in range(n)])
        buffer += sampler.case_samples(case, labels)
        while len(buffer) >= chunk_size:
            dgl.save_graphs(os.path.join(out_dir, f"chunk_{chunk:04d}.bin"), buffer[:chunk_size])
            buffer, total, chunk = buffer[chunk_size:], total + chunk_size, chunk + 1
        if max_samples is not None and total + len(buffer) >= max_samples:
            break
    if max_samples is not None:
        buffer = buffer[: max(max_samples - total, 0)]
    if buffer:
        dgl.save_graphs(os.path.join(out_dir, f"chunk_{chunk:04d}.bin"), buffer)
        total += len(buffer)
    return total


def load_graphs(data_dir: str) -> list[dgl.DGLGraph]:
    files = sorted(glob.glob(os.path.join(data_dir, "chunk_*.bin")))
    if not files:
        raise FileNotFoundError(f"no chunk_*.bin files in {data_dir}")
    graphs = []
    for f in files:
        graphs += dgl.load_graphs(f)[0]
    return graphs
