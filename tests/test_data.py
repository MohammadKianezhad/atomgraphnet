import os

import numpy as np
import torch

from atomgraphnet.dataset import event_windows, random_frames
from atomgraphnet.deformation import (accumulated_gradients, decaying_increments, load_case_gradient, load_cases,
                                      num_increments)
from atomgraphnet.io import Snapshot, read_dump, write_dump
from atomgraphnet.normalization import Standardizer
from atomgraphnet.smoothing import path_weighted_moving_average
from test_model import random_graph


def test_increments_compose_to_total():
    F = load_case_gradient((3, -2, 4), (0.2, 0.2, 0.2), (8, 8, 8))
    assert F[0, 1] == 0.1 and F[1, 0] == 0.0
    n = num_increments(F)
    assert n == round(0.1 / 5e-4)
    total = accumulated_gradients(decaying_increments(F, n))[-1]
    np.testing.assert_allclose(total, F, atol=1e-10)


def test_load_cases():
    assert len(load_cases((2, 2, 2))) == 26
    assert len(load_cases((1, 1, 1), symmetric=True)) == 26
    assert len(load_cases((8, 8, 8), symmetric=[False, True, True])) == 9 * 17 * 17 - 1


def test_equal_increments():
    F = load_case_gradient((5, 3, 6), (0.2, 0.2, 0.2), (8, 8, 8))
    n = num_increments(F)
    acc = accumulated_gradients(decaying_increments(F, n))
    assert n == 300
    np.testing.assert_allclose(acc[200][[0, 1, 0], [0, 1, 1]], [1.08169, 1.04939, 0.09688], atol=1e-5)  # MD record


def test_random_frames():
    rng = np.random.default_rng(0)
    frames = random_frames(0, 100, 3, 10, rng)
    steps = np.diff(frames)
    assert frames[0] == 0 and frames[-1] < 100
    assert steps.min() >= 3 and steps.max() < 10


def test_event_windows():
    labels = np.zeros(100, int)
    labels[40:45] = 1
    labels[80:] = 2
    disl, void = event_windows(labels, margin=9)
    assert disl == (31, 52) and void == 71


def test_smoothing_keeps_constant_and_damps_noise():
    rng = np.random.default_rng(0)
    x = np.ones((5, 200, 3))
    np.testing.assert_allclose(path_weighted_moving_average(x, 20), x)
    noisy = x + 0.1 * rng.standard_normal(x.shape)
    assert np.std(path_weighted_moving_average(noisy, 20) - x) < 0.5 * np.std(noisy - x)


def test_dump_roundtrip(tmp_path):
    atoms = np.column_stack([np.arange(1, 6), np.ones(5), np.random.rand(5, 3)])
    bounds = np.array([[0.0, 10.0, 0.5], [0.0, 10.0, 0.0], [0.0, 10.0, 0.0]])
    path = os.path.join(tmp_path, "dump.1.lammpstrj")
    write_dump(path, Snapshot(7, bounds, atoms[::-1]))
    snap = read_dump(path)
    assert snap.step == 7
    np.testing.assert_allclose(snap.positions, atoms[:, 2:5], atol=1e-6)
    np.testing.assert_allclose(snap.bounds, bounds)


def test_standardizer():
    graphs = [random_graph() for _ in range(5)]
    for g in graphs:
        g.ndata["x"][:, 2] = 7.0  # constant column is dropped
        g.ndata["x"][:, -3:] = g.ndata["domain"]
        g.ndata["y"] = torch.randn(g.num_nodes(), 3) * 0.1 + 0.5
    norm = Standardizer().fit(graphs)
    assert norm.node_dim == 9
    g = graphs[0]
    y = g.ndata["y"].clone()
    dom = g.ndata["domain"].clone()
    norm.apply(g)
    assert torch.equal(g.ndata["x"][:, -3:], dom)
    torch.testing.assert_close(norm.displacement(g.ndata["y"]), y)
    restored = Standardizer.from_state_dict(norm.state_dict())
    torch.testing.assert_close(restored.edges(torch.ones(2, 4)), norm.edges(torch.ones(2, 4)))


def test_random_walk_noise():
    from atomgraphnet.dataset import SamplingConfig, TrajectorySampler

    sampler = TrajectorySampler.__new__(TrajectorySampler)
    sampler.cfg, sampler.rng = SamplingConfig(noise_std=0.03), np.random.default_rng(0)
    noise = sampler.random_walk_noise(50, 2000)
    assert noise.shape == (50, 2000, 3)
    assert np.all(noise[0] == 0)
    assert abs(noise[-1].std() - 0.03) < 0.003
