"""End to end on a synthetic trajectory: dataset -> training -> rollout."""

import os

import numpy as np

from atomgraphnet.cli import load_config
from atomgraphnet.dataset import SamplingConfig, build_dataset
from atomgraphnet.geometry import bounds_from_cell, lattice_vectors
from atomgraphnet.io import Snapshot, frame_path, write_dump
from atomgraphnet.rollout import Simulator
from atomgraphnet.train import Trainer
from conftest import fcc_cell

CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")


def synthetic_trajectory(root, case, frames=30, rate=0.002, seed=0):
    """Uniaxial stretch along x with a little noise, written as LAMMPS dumps."""
    rng = np.random.default_rng(seed)
    pos0, bounds0 = fcc_cell(2)
    a, b, c, o = lattice_vectors(bounds0)
    atoms = np.column_stack([np.arange(1, len(pos0) + 1), np.ones(len(pos0)), pos0])
    write_dump(os.path.join(root, "dump.0.lammpstrj"), Snapshot(0, bounds0, atoms))
    for t in range(1, frames):
        s = 1 + rate * t
        pos = pos0 * [s, 1, 1] + 0.01 * rng.standard_normal(pos0.shape)
        bounds = bounds_from_cell(a * s, b, c, o * [s, 1, 1])
        write_dump(frame_path(root, case, t), Snapshot(t, bounds, np.column_stack([atoms[:, :2], pos])))


def test_dataset_train_rollout(tmp_path):
    md = os.path.join(tmp_path, "md")
    synthetic_trajectory(md, (1, 0, 0))
    synthetic_trajectory(md, (2, 0, 0), seed=1)
    data = os.path.join(tmp_path, "data")
    n = build_dataset(md, data, [(1, 0, 0), (2, 0, 0)], SamplingConfig(passes_elastic=3), (0.2, 0.2, 0.2), (8, 8, 8),
                      chunk_size=8, detect_events=False)
    assert n > 10

    out = os.path.join(tmp_path, "run")
    cfg = load_config(CONFIG, [f"paths.dataset_dir={data}", f"train.output_dir={out}", "train.epochs=3",
                               "train.val_size=4", "train.batch_size=4", "train.val_interval=1",
                               "train.num_workers=0", "model.hidden_dim=16", "model.processor_size=2"])
    Trainer(cfg).fit()
    assert os.path.exists(os.path.join(out, "checkpoints", "best.pt"))
    with open(os.path.join(out, "history.csv")) as f:
        assert len(f.readlines()) == 4

    sim = Simulator(os.path.join(out, "checkpoints", "best.pt"), device="cpu")
    from atomgraphnet.io import read_dump
    frames = [read_dump(frame_path(md, (1, 0, 0), t)) for t in range(30)]
    grads = [np.eye(3)] * 30
    traj = sim.rollout(frames[0], [f.bounds for f in frames], grads, stride=5)
    assert len(traj) == 6 and np.isfinite(traj[-1]).all()
