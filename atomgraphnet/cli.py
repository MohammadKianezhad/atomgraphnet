"""Command-line interface: ``atomgraphnet {simulate,smooth,dataset,train,rollout} --config FILE``."""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import yaml

from .deformation import accumulated_gradients, decaying_increments, load_case_gradient, load_cases, num_increments


def load_config(path: str, overrides: list[str]) -> dict:
    """Read a YAML config; ``overrides`` are ``section.key=value`` strings."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def _cases(cfg):
    return load_cases(cfg["loading"]["num_steps"], cfg["loading"]["symmetric"])


def _shard(items, args):
    """Split work between array-job tasks (``--task i --num-tasks n``)."""
    return items[args.task::args.num_tasks]


def cmd_simulate(cfg, args):
    from .simulation import MDConfig, deform, relax

    md = MDConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg["md"].items()})
    root = cfg["paths"]["md_dir"]
    box_file = os.path.join(root, "box.0.txt")
    if not os.path.exists(os.path.join(root, "relaxed.restart")):
        np.savetxt(box_file, relax(md, root))
    box0 = np.loadtxt(box_file)
    for case in _shard(_cases(cfg), args):
        n = deform(md, root, case, cfg["loading"]["max_increment"], cfg["loading"]["num_steps"], box0)
        logging.info("load case %s: %d increments", case, n)


def cmd_smooth(cfg, args):
    from .smoothing import smooth_case

    s = cfg["smoothing"]
    for case in _shard(_cases(cfg), args):
        n = smooth_case(cfg["paths"]["md_dir"], cfg["paths"]["smooth_dir"], case, s["window"], s["power"])
        logging.info("load case %s: %d frames smoothed", case, n)


def cmd_dataset(cfg, args):
    from .dataset import SamplingConfig, build_dataset

    s = dict(cfg["sampling"], csp_thresholds=tuple(cfg["sampling"]["csp_thresholds"]))
    sampling = SamplingConfig(**s, decay=cfg["md"]["decay"], strain_per_increment=cfg["md"]["strain_per_increment"])
    d = cfg["dataset"]
    n = build_dataset(cfg["paths"]["smooth_dir"], cfg["paths"]["dataset_dir"], _cases(cfg), sampling,
                      cfg["loading"]["max_increment"], cfg["loading"]["num_steps"], d["max_samples"],
                      d["chunk_size"], d["detect_events"], d["seed"])
    logging.info("%d samples written to %s", n, cfg["paths"]["dataset_dir"])


def cmd_train(cfg, args):
    from .train import Trainer

    Trainer(cfg).fit()


def cmd_rollout(cfg, args):
    from .io import Snapshot, count_frames, frame_path, read_dump, trajectory_dir, write_dump
    from .rollout import Simulator

    r, root = cfg["rollout"], cfg["paths"]["smooth_dir"]
    case = tuple(r["case"])
    F = load_case_gradient(case, cfg["loading"]["max_increment"], cfg["loading"]["num_steps"])
    grads = accumulated_gradients(decaying_increments(F, num_increments(F, cfg["md"]["strain_per_increment"]),
                                                      cfg["md"]["decay"]))
    n = count_frames(trajectory_dir(root, case)) + 1
    frames = [read_dump(frame_path(root, case, t)) for t in range(n)]
    sim = Simulator(r["checkpoint"], cfg["sampling"]["cutoff"], tuple(cfg["sampling"]["csp_thresholds"]))
    positions = sim.rollout(frames[0], [f.bounds for f in frames], grads, r["stride"])
    out = r["output_dir"]
    for i, pos in enumerate(positions):
        ref = frames[i * r["stride"]]
        atoms = ref.atoms[:, :5].copy()
        atoms[:, 2:5] = pos
        write_dump(os.path.join(out, f"dump.{i * r['stride']}.lammpstrj"), Snapshot(ref.step, ref.bounds, atoms))
    logging.info("%d predicted frames written to %s", len(positions), out)


COMMANDS = {"simulate": cmd_simulate, "smooth": cmd_smooth, "dataset": cmd_dataset,
            "train": cmd_train, "rollout": cmd_rollout}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="atomgraphnet", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config entries")
    parser.add_argument("--task", type=int, default=0, help="index of this task in an array job")
    parser.add_argument("--num-tasks", type=int, default=1, help="number of tasks in an array job")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    COMMANDS[args.command](load_config(args.config, args.set), args)


if __name__ == "__main__":
    main()
