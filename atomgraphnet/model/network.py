"""Encoder-processor-decoder graph network for atom displacements."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .blocks import EdgeBlock, MoEEdgeBlock, MoENodeBlock, NodeBlock
from .mlp import MLP


@dataclass
class ModelConfig:
    node_in: int
    edge_in: int = 4
    out_dim: int = 3
    hidden_dim: int = 128
    mlp_layers: int = 2
    processor_size: int = 15
    num_classes: int = 3
    moe_nodes: bool = True
    moe_edges: bool = True
    routing: str = "fixed"  # "fixed" or "learned"
    prior_scale: float = 4.0
    hard_routing: bool = True
    straight_through: bool = True
    gate_hidden_layers: int = 1
    gradient_checkpointing: bool = False


class AtomGraphNet(nn.Module):
    """MeshGraphNet-style network with optional mixture-of-experts processor blocks.

    Inputs are a DGL graph with ``ndata['x']`` (node features), ``edata['x']`` (edge
    features) and ``ndata['domain']`` (one-hot structure class). The output is the
    (normalised) displacement of every atom over the next loading increment.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, n = cfg.hidden_dim, cfg.mlp_layers
        self.node_encoder = MLP(cfg.node_in, d, d, n)
        self.edge_encoder = MLP(cfg.edge_in, d, d, n)
        moe = dict(num_classes=cfg.num_classes, routing=cfg.routing, prior_scale=cfg.prior_scale,
                   hard=cfg.hard_routing, straight_through=cfg.straight_through,
                   gate_hidden_layers=cfg.gate_hidden_layers)
        layers = []
        for _ in range(cfg.processor_size):
            layers.append(MoEEdgeBlock(d, n, **moe) if cfg.moe_edges else EdgeBlock(d, n))
            layers.append(MoENodeBlock(d, n, **moe) if cfg.moe_nodes else NodeBlock(d, n))
        self.processor = nn.ModuleList(layers)
        self.decoder = MLP(d, cfg.out_dim, d, n, layer_norm=False)

    def forward(self, graph) -> Tensor:
        src, dst = graph.edges()
        domain = graph.ndata["domain"].float()
        h = self.node_encoder(graph.ndata["x"])
        e = self.edge_encoder(graph.edata["x"])
        for edge_block, node_block in zip(self.processor[0::2], self.processor[1::2]):
            if self.cfg.gradient_checkpointing and self.training:
                e = checkpoint(edge_block, e, h, src, dst, domain, use_reentrant=False)
                h = checkpoint(node_block, e, h, src, dst, domain, use_reentrant=False)
            else:
                e = edge_block(e, h, src, dst, domain)
                h = node_block(e, h, src, dst, domain)
        return self.decoder(h)

    def expert_usage(self) -> dict[str, Tensor]:
        """Mean fraction of atoms and bonds sent to each expert in the last forward pass."""
        usage = {}
        for kind in ("node", "edge"):
            cls = MoENodeBlock if kind == "node" else MoEEdgeBlock
            stats = [m.last_usage for m in self.processor if isinstance(m, cls) and m.last_usage is not None]
            if stats:
                usage[kind] = torch.stack(stats).mean(0)
        return usage

    def save(self, path: str, **extra) -> None:
        torch.save({"config": asdict(self.cfg), "state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path: str, map_location="cpu") -> tuple["AtomGraphNet", dict]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(ModelConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        return model, ckpt
