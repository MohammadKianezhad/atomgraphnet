"""Training loop with mixed precision and multi-GPU data parallelism.

Launch on one GPU with ``atomgraphnet train --config ...`` or on several with
``torchrun --nproc_per_node=4 -m atomgraphnet train --config ...``.
"""

from __future__ import annotations

import csv
import logging
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from dgl.dataloading import GraphDataLoader
from torch.nn.parallel import DistributedDataParallel

from .dataset import load_graphs
from .losses import strain_loss, weighted_mse
from .model import AtomGraphNet, ModelConfig
from .normalization import Standardizer

log = logging.getLogger("atomgraphnet")


class Distributed:
    def __init__(self):
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.rank = int(os.environ.get("RANK", 0))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.device = torch.device("cpu")
        if self.world_size > 1:
            dist.init_process_group("nccl" if self.device.type == "cuda" else "gloo")

    @property
    def main(self) -> bool:
        return self.rank == 0

    def mean(self, value: float) -> float:
        if self.world_size == 1:
            return value
        t = torch.tensor([value], device=self.device)
        dist.all_reduce(t)
        return t.item() / self.world_size

    def barrier(self):
        if self.world_size > 1:
            dist.barrier()


def split(graphs, val_size: int, seed: int):
    idx = np.random.default_rng(seed).permutation(len(graphs))
    return [graphs[i] for i in idx[val_size:]], [graphs[i] for i in idx[:val_size]]


class Trainer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dist = Distributed()
        t, m, lcfg = cfg["train"], cfg["model"], cfg["loss"]
        self.out = t["output_dir"]
        os.makedirs(os.path.join(self.out, "checkpoints"), exist_ok=True)
        torch.manual_seed(t["seed"])

        graphs = load_graphs(cfg["paths"]["dataset_dir"])
        train_graphs, val_graphs = split(graphs, t["val_size"], t["seed"])
        self.norm = Standardizer(keep_last=m["num_classes"]).fit(train_graphs)
        for g in graphs:
            self.norm.apply(g)

        ddp = self.dist.world_size > 1
        self.train_loader = GraphDataLoader(train_graphs, batch_size=t["batch_size"], shuffle=True,
                                            drop_last=True, use_ddp=ddp, num_workers=t["num_workers"])
        self.val_loader = GraphDataLoader(val_graphs, batch_size=t["batch_size"], shuffle=False,
                                          use_ddp=ddp, num_workers=t["num_workers"])

        model_cfg = ModelConfig(node_in=self.norm.node_dim, edge_in=graphs[0].edata["x"].shape[1], **m)
        self.model = AtomGraphNet(model_cfg).to(self.dist.device)
        self.net = self.model
        if ddp:
            # with fixed routing an expert may receive no atoms in a batch
            self.net = DistributedDataParallel(self.model, device_ids=[self.dist.local_rank]
                                               if self.dist.device.type == "cuda" else None,
                                               find_unused_parameters=m["moe_nodes"] or m["moe_edges"])

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        steps = t["epochs"] * len(self.train_loader)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=steps, eta_min=t["lr_min"])
        self.amp = t["amp"] and self.dist.device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self.class_weights = tuple(lcfg["class_weights"])
        self.frame_scale = lcfg["frame_scale"]
        self.strain_weight = lcfg["strain_weight"]
        self.strain_length = lcfg["strain_length_scale"]
        self.epoch, self.best = 0, float("inf")
        self._resume()

    # ---------------------------------------------------------------------------
    def loss(self, g, pred):
        y, dom = g.ndata["y"], g.ndata["domain"]
        loss = weighted_mse(pred, y, dom, g.batch_num_nodes(), self.class_weights, self.frame_scale)
        terms = {"displacement": loss.item()}
        if self.strain_weight > 0:
            src, dst = g.edges()
            with torch.autocast(self.dist.device.type, enabled=False):
                ls = strain_loss(self.norm.displacement(pred.float()), self.norm.displacement(y),
                                 g.edata["r"], src, dst, self.strain_length)
            loss = loss + self.strain_weight * ls
            terms["strain"] = ls.item()
        return loss, terms

    def train_epoch(self) -> dict:
        self.net.train()
        if self.dist.world_size > 1:
            self.train_loader.set_epoch(self.epoch)
        sums: dict[str, float] = {}
        for n, g in enumerate(self.train_loader, 1):
            g = g.to(self.dist.device)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.dist.device.type, enabled=self.amp):
                pred = self.net(g)
            loss, terms = self.loss(g, pred)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            for k, v in {"loss": loss.item(), **terms}.items():
                sums[k] = sums.get(k, 0.0) + v
        return {k: self.dist.mean(v / n) for k, v in sums.items()}

    @torch.no_grad()
    def validate(self) -> float:
        """Plain MSE of the normalised displacement on the held-out transitions."""
        self.net.eval()
        total, count = 0.0, 0
        for g in self.val_loader:
            g = g.to(self.dist.device)
            with torch.autocast(self.dist.device.type, enabled=self.amp):
                pred = self.net(g)
            total += torch.nn.functional.mse_loss(pred.float(), g.ndata["y"]).item()
            count += 1
        return self.dist.mean(total / max(count, 1))

    # ---------------------------------------------------------------------------
    def save(self, path: str):
        self.model.save(path, normalizer=self.norm.state_dict(), optimizer=self.optimizer.state_dict(),
                        scheduler=self.scheduler.state_dict(), scaler=self.scaler.state_dict(),
                        epoch=self.epoch, best=self.best)

    def _resume(self):
        path = os.path.join(self.out, "checkpoints", "last.pt")
        if not os.path.exists(path):
            return
        ckpt = torch.load(path, map_location=self.dist.device, weights_only=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.epoch, self.best = ckpt["epoch"] + 1, ckpt["best"]
        if self.dist.main:
            log.info("resumed from %s at epoch %d", path, self.epoch)

    def fit(self):
        t = self.cfg["train"]
        history = os.path.join(self.out, "history.csv")
        for self.epoch in range(self.epoch, t["epochs"]):
            start = time.time()
            stats = self.train_epoch()
            row = {"epoch": self.epoch, **stats, "lr": self.scheduler.get_last_lr()[0]}
            if self.epoch % t["val_interval"] == 0 or self.epoch == t["epochs"] - 1:
                row["val_mse"] = self.validate()
            if self.dist.main:
                if "val_mse" in row and row["val_mse"] < self.best:
                    self.best = row["val_mse"]
                    self.save(os.path.join(self.out, "checkpoints", "best.pt"))
                if self.epoch % t["checkpoint_interval"] == 0 or self.epoch == t["epochs"] - 1:
                    self.save(os.path.join(self.out, "checkpoints", "last.pt"))
                usage = self.model.expert_usage()
                msg = " ".join(f"{k}={v:.4e}" for k, v in row.items() if k != "epoch")
                log.info("epoch %d %s (%.0fs)", self.epoch, msg, time.time() - start)
                for kind, u in usage.items():
                    log.info("  %s expert usage: %s", kind, np.round(u.cpu().numpy(), 3).tolist())
                new = not os.path.exists(history)
                with open(history, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "displacement", "strain", "lr", "val_mse"])
                    if new:
                        writer.writeheader()
                    writer.writerow(row)
            self.dist.barrier()
        if self.dist.world_size > 1:
            dist.destroy_process_group()
