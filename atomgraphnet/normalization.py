"""Feature standardisation fitted on the training graphs."""

from __future__ import annotations

import torch
from torch import Tensor


class _Stats:
    def __init__(self):
        self.n = 0
        self.s = None
        self.ss = None

    def update(self, x: Tensor) -> None:
        x = x.double()
        self.n += x.shape[0]
        self.s = x.sum(0) if self.s is None else self.s + x.sum(0)
        self.ss = (x**2).sum(0) if self.ss is None else self.ss + (x**2).sum(0)

    def result(self) -> tuple[Tensor, Tensor]:
        mean = self.s / self.n
        std = (self.ss / self.n - mean**2).clamp_min(0).sqrt()
        return mean.float(), std.float()


class Standardizer:
    """Zero-mean, unit-variance scaling of node features, edge features and targets.

    Node feature columns that never vary in the training set (for example cell-edge distances
    along an axis that is never loaded) are dropped. The last ``keep_last`` node columns, the
    one-hot structure class, are passed through unchanged.
    """

    def __init__(self, keep_last: int = 3):
        self.keep_last = keep_last
        self.params: dict[str, Tensor] = {}

    # fitting -----------------------------------------------------------------
    def fit(self, graphs) -> "Standardizer":
        stats = {k: _Stats() for k in ("x", "e", "y")}
        for g in graphs:
            stats["x"].update(g.ndata["x"][:, : -self.keep_last])
            stats["e"].update(g.edata["x"])
            stats["y"].update(g.ndata["y"])
        for k, st in stats.items():
            mean, std = st.result()
            self.params[f"{k}_mean"], self.params[f"{k}_std"] = mean, std
        keep = self.params["x_std"] > 0
        self.params["x_keep"] = keep
        self.params["x_mean"] = self.params["x_mean"][keep]
        self.params["x_std"] = self.params["x_std"][keep]
        for k in ("e", "y"):
            self.params[f"{k}_std"] = self.params[f"{k}_std"].clamp_min(1e-12)
        return self

    @property
    def node_dim(self) -> int:
        return int(self.params["x_keep"].sum()) + self.keep_last

    # transforms ----------------------------------------------------------------
    def nodes(self, x: Tensor) -> Tensor:
        p = self._on(x.device)
        core = x[:, : -self.keep_last][:, p["x_keep"]]
        return torch.cat([(core - p["x_mean"]) / p["x_std"], x[:, -self.keep_last:]], dim=1)

    def edges(self, e: Tensor) -> Tensor:
        p = self._on(e.device)
        return (e - p["e_mean"]) / p["e_std"]

    def targets(self, y: Tensor) -> Tensor:
        p = self._on(y.device)
        return (y - p["y_mean"]) / p["y_std"]

    def displacement(self, y_scaled: Tensor) -> Tensor:
        """Inverse of :meth:`targets`: network output to displacement in Angstrom."""
        p = self._on(y_scaled.device)
        return y_scaled * p["y_std"] + p["y_mean"]

    def apply(self, g):
        """Scale node features, edge features and targets of a graph in place."""
        g.ndata["x"] = self.nodes(g.ndata["x"])
        g.edata["x"] = self.edges(g.edata["x"])
        if "y" in g.ndata:
            g.ndata["y"] = self.targets(g.ndata["y"])
        return g

    # io ------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"keep_last": self.keep_last, **self.params}

    @classmethod
    def from_state_dict(cls, state: dict) -> "Standardizer":
        state = dict(state)
        obj = cls(state.pop("keep_last"))
        obj.params = state
        return obj

    def _on(self, device) -> dict[str, Tensor]:
        if not self.params:
            raise RuntimeError("Standardizer is not fitted")
        return {k: v.to(device) for k, v in self.params.items()}
