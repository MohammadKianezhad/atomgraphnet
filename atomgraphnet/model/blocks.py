"""Message-passing blocks of the processor.

Each processor layer is an edge update followed by a node update, both residual. The plain
blocks use one MLP. The mixture-of-experts blocks keep several MLPs ("experts") and decide per
atom (node block) or per bond (edge block) which expert updates it, based on the local
structure class of the atoms involved (crystalline, distorted, defect; see
:func:`atomgraphnet.features.csp_classes`).

Two routing modes are available:

``fixed``
    Each atom goes to the expert of its class, each bond to the expert of its
    ``(source class, destination class)`` pair. Only the selected expert is evaluated.
``learned``
    A small gate network produces logits that are added to ``prior_scale * class_prior`` and
    passed through a softmax. The last layer of the gate starts at zero, so training starts
    from the class-based routing and may move away from it. With ``hard=True`` the forward
    pass uses the arg-max expert and gradients flow through the soft gates
    (straight-through estimator).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .mlp import MLP

ROUTING_MODES = ("fixed", "learned")


def aggregate(efeat: Tensor, dst: Tensor, num_nodes: int) -> Tensor:
    """Sum of incoming edge features at every node."""
    out = efeat.new_zeros(num_nodes, efeat.shape[1])
    return out.index_add_(0, dst, efeat)


def _route_by_index(x: Tensor, route: Tensor, experts: nn.ModuleList) -> Tensor:
    """Apply ``experts[route[i]]`` to row ``i`` of ``x``, evaluating each expert once."""
    out = None
    for k, expert in enumerate(experts):
        idx = torch.nonzero(route == k, as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        y = expert(x[idx])
        if out is None:
            out = y.new_zeros(x.shape[0], y.shape[1])
        out[idx] = y.to(out.dtype)
    return out


def _mix(x: Tensor, gates: Tensor, experts: nn.ModuleList) -> Tensor:
    """Gate-weighted sum of all experts."""
    return sum(gates[:, k:k + 1] * expert(x) for k, expert in enumerate(experts))


def _gate(logits: Tensor, hard: bool, straight_through: bool) -> Tensor:
    soft = torch.softmax(logits.float(), dim=-1)
    if not hard:
        return soft
    one_hot = nn.functional.one_hot(soft.argmax(-1), soft.shape[-1]).to(soft.dtype)
    return one_hot + soft - soft.detach() if straight_through else one_hot


class EdgeBlock(nn.Module):
    """``e <- e + MLP([e, h_src, h_dst])``."""

    def __init__(self, dim: int = 128, hidden_layers: int = 2):
        super().__init__()
        self.mlp = MLP(3 * dim, dim, dim, hidden_layers)

    def forward(self, efeat, nfeat, src, dst, domain):
        return efeat + self.mlp(torch.cat([efeat, nfeat[src], nfeat[dst]], dim=-1))


class NodeBlock(nn.Module):
    """``h <- h + MLP([sum_in e, h])``."""

    def __init__(self, dim: int = 128, hidden_layers: int = 2):
        super().__init__()
        self.mlp = MLP(2 * dim, dim, dim, hidden_layers)

    def forward(self, efeat, nfeat, src, dst, domain):
        return nfeat + self.mlp(torch.cat([aggregate(efeat, dst, nfeat.shape[0]), nfeat], dim=-1))


class _MoEBase(nn.Module):
    def __init__(self, in_dim: int, dim: int, hidden_layers: int, num_experts: int, routing: str,
                 prior_scale: float, hard: bool, straight_through: bool, gate_hidden_layers: int):
        super().__init__()
        if routing not in ROUTING_MODES:
            raise ValueError(f"routing must be one of {ROUTING_MODES}, got {routing!r}")
        self.routing = routing
        self.prior_scale = prior_scale
        self.hard = hard
        self.straight_through = straight_through
        self.experts = nn.ModuleList(MLP(in_dim, dim, dim, hidden_layers) for _ in range(num_experts))
        self.gate = None
        if routing == "learned":
            self.gate = MLP(in_dim, num_experts, dim, gate_hidden_layers, layer_norm=False)
            nn.init.zeros_(self.gate.last_linear.weight)
            nn.init.zeros_(self.gate.last_linear.bias)
        self.last_usage: Tensor | None = None  # fraction of inputs per expert, for monitoring

    def _route(self, x: Tensor, prior: Tensor) -> Tensor:
        if self.routing == "fixed":
            route = prior.argmax(-1)
            self.last_usage = torch.bincount(route, minlength=len(self.experts)).float() / route.numel()
            return _route_by_index(x, route, self.experts)
        logits = self.gate(x).float() + self.prior_scale * prior
        gates = _gate(logits, self.hard, self.straight_through)
        self.last_usage = gates.detach().mean(0)
        return _mix(x, gates.to(x.dtype), self.experts)


class MoEEdgeBlock(_MoEBase):
    """Edge update with ``K**2`` experts, one per pair of structure classes."""

    def __init__(self, dim: int = 128, hidden_layers: int = 2, num_classes: int = 3,
                 routing: str = "fixed", prior_scale: float = 4.0, hard: bool = True,
                 straight_through: bool = True, gate_hidden_layers: int = 1):
        super().__init__(3 * dim, dim, hidden_layers, num_classes**2, routing, prior_scale, hard,
                         straight_through, gate_hidden_layers)

    def forward(self, efeat, nfeat, src, dst, domain):
        x = torch.cat([efeat, nfeat[src], nfeat[dst]], dim=-1)
        pair_prior = (domain[src][:, :, None] * domain[dst][:, None, :]).flatten(1)
        return efeat + self._route(x, pair_prior)


class MoENodeBlock(_MoEBase):
    """Node update with ``K`` experts, one per structure class."""

    def __init__(self, dim: int = 128, hidden_layers: int = 2, num_classes: int = 3,
                 routing: str = "fixed", prior_scale: float = 4.0, hard: bool = True,
                 straight_through: bool = True, gate_hidden_layers: int = 1):
        super().__init__(2 * dim, dim, hidden_layers, num_classes, routing, prior_scale, hard,
                         straight_through, gate_hidden_layers)

    def forward(self, efeat, nfeat, src, dst, domain):
        x = torch.cat([aggregate(efeat, dst, nfeat.shape[0]), nfeat], dim=-1)
        return nfeat + self._route(x, domain)
