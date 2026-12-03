"""Multilayer perceptron used throughout the network."""

from __future__ import annotations

from torch import nn


class MLP(nn.Sequential):
    """``Linear -> act`` repeated ``hidden_layers`` times, a final ``Linear`` and optional LayerNorm."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 128, hidden_layers: int = 2,
                 layer_norm: bool = True, activation: type[nn.Module] = nn.SiLU):
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), activation()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), activation()]
        layers.append(nn.Linear(hidden_dim, out_dim))
        if layer_norm:
            layers.append(nn.LayerNorm(out_dim))
        super().__init__(*layers)

    @property
    def last_linear(self) -> nn.Linear:
        return [m for m in self if isinstance(m, nn.Linear)][-1]
