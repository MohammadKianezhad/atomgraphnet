"""Draws docs/gnn_vs_md.png: autoregressive rollouts of a trained model against the reference MD.

Usage: python gnn_vs_md.py MD_DIR ROLLOUT_FROM_0 ROLLOUT_FROM_170

MD_DIR holds the smoothed MD frames of the load path (dump.<t>.lammpstrj, with dump.0 the
starting cell of the first rollout). The two rollout folders hold the predicted frames written by
rollouts started from increment 0 and from increment 170 of the same path. The predicted frames
were saved with Gaussian jitter of 0.09 Angstrom per coordinate (added for the stress
evaluation), so position errors cannot fall below sqrt(3) * 0.09 = 0.156 Angstrom.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from atomgraphnet.geometry import lattice_vectors  # noqa: E402
from atomgraphnet.io import read_dump  # noqa: E402
from style import ACCENT, INK, MUTED, RULE, setup  # noqa: E402

md_dir, roll0_dir, roll170_dir = sys.argv[1:4]
JITTER = 0.09
FLOOR = np.sqrt(3) * JITTER
END_ELASTIC, END_SLIP, T_SNAP = 162, 255, 210
setup()


def md(t):
    return read_dump(os.path.join(md_dir, f"dump.{t}.lammpstrj"))


def cell(snap):
    a, b, c, o = lattice_vectors(snap.bounds)
    return np.stack([a, b, c]), o


def mic(d, C):
    f = d @ np.linalg.inv(C)
    return (f - np.round(f)) @ C


def wrapped(pos, C, o):
    return (((pos - o) @ np.linalg.inv(C)) % 1.0) @ C


def rms(v):
    return float(np.sqrt((v ** 2).sum(1).mean()))


def compare(pred_dir, start, end):
    """Per predicted frame: increment, GNN error, MD displacement and its non-affine part (RMS, A)."""
    s0 = md(start)
    C0, o0 = cell(s0)
    frames = sorted(int(n.split(".")[1]) for n in os.listdir(pred_dir) if n.startswith("dump."))
    rows, fields = [], {}
    for t in [t for t in frames if t <= end]:
        p, m = read_dump(os.path.join(pred_dir, f"dump.{t}.lammpstrj")), md(t)
        C, o = cell(m)
        affine = (s0.positions - o0) @ np.linalg.inv(C0) @ C + o     # start frame carried by the cell
        na_md = mic(m.positions - affine, C)
        na_gnn = mic(p.positions - affine, C)
        na_md -= na_md.mean(0)
        na_gnn -= na_gnn.mean(0)
        rows.append([t, rms(mic(p.positions - m.positions, C)), rms(mic(m.positions - s0.positions, C)), rms(na_md)])
        fields[t] = (wrapped(m.positions, C, o), na_md, na_gnn)
    return np.array(rows), fields


elastic, _ = compare(roll0_dir, 0, END_ELASTIC)
slip, fields = compare(roll170_dir, 170, END_SLIP)

# ----------------------------------------------------------------------------- figure
fig = plt.figure(figsize=(16, 9.0))
fig.text(0.03, 0.958, "Rollout against the reference simulation", fontsize=17, fontweight="bold", color=INK)
fig.text(0.03, 0.922, "Trained model with node and edge experts, rolled out on its own predictions along the load "
         "path shown above, 3-9 increments per step", fontsize=11.5, color=MUTED)

# (a) snapshots and parity, rollout from 170
fig.text(0.03, 0.86, f"a   The rollout reproduces the first slip event: increment {T_SNAP}, "
         f"{sum(slip[:, 0] <= T_SNAP)} steps after restarting from MD at increment 170",
         fontsize=12.5, fontweight="bold", color=INK)
pos, na_md, na_gnn = fields[T_SNAP]
cmap = LinearSegmentedColormap.from_list("disp", ["#E9EEF4", "#9DB8DB", ACCENT, "#0B2F5E"])
vmin, vmax = 0.3, 1.6
for i, (name, na) in enumerate((("Reference MD", na_md), ("AtomGraphNet", na_gnn))):
    ax = fig.add_axes([0.0 + 0.225 * i, 0.44, 0.24, 0.4], projection="3d")
    mag = np.linalg.norm(na, axis=1)
    order = np.argsort(mag)
    ax.scatter(*pos[order].T, c=mag[order], cmap=cmap, vmin=vmin, vmax=vmax, s=np.where(mag[order] > 0.6, 10, 3),
               linewidths=0, depthshade=False)
    ax.view_init(elev=18, azim=-58)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.text2D(0.5, 0.95, name, transform=ax.transAxes, ha="center", fontsize=12.5, fontweight="bold", color=INK)
    ax.text2D(0.5, 0.02, f"{100 * np.mean(mag > 1):.0f}% of atoms moved more than 1 Å",
              transform=ax.transAxes, ha="center", fontsize=10, color=MUTED)

cax = fig.add_axes([0.11, 0.425, 0.24, 0.014])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax)), cax=cax, orientation="horizontal")
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=9.5, length=0)
cb.set_label("non-affine displacement since increment 170 (Å)", fontsize=10, color=MUTED)

ax_p = fig.add_axes([0.53, 0.47, 0.18, 0.32])
lim = 1.3
ax_p.plot([-lim, lim], [-lim, lim], color=RULE, lw=1.2, zorder=0)
ax_p.scatter(na_md[:, :2].ravel(), na_gnn[:, :2].ravel(), s=3, color=ACCENT, alpha=0.25, linewidths=0)
ax_p.set_xlim(-lim, lim)
ax_p.set_ylim(-lim, lim)
ax_p.set_aspect("equal")
ax_p.set_xlabel("MD (Å)")
ax_p.set_ylabel("AtomGraphNet (Å)")
ax_p.set_title("x and y components, every atom", fontsize=10.5, color=MUTED, loc="left")
r = np.corrcoef(na_md[:, :2].ravel(), na_gnn[:, :2].ravel())[0, 1]
ax_p.text(0.04, 0.93, f"r = {r:.2f}", transform=ax_p.transAxes, fontsize=11, color=INK, fontweight="bold")

e = slip[slip[:, 0] == T_SNAP][0]
model_err = np.sqrt(max(e[1] ** 2 - FLOOR ** 2, 0))
facts = [
    (f"{e[3]:.2f} Å", "RMS non-affine motion\nof the atoms in MD"),
    (f"{e[1]:.2f} Å", f"RMS position error, incl.\n{FLOOR:.2f} Å of jitter in the\nsaved frames"),
    (f"≈{model_err:.2f} Å", "model error once the\njitter is removed"),
]
for k, (big, small) in enumerate(facts):
    y = 0.75 - 0.12 * k
    fig.text(0.76, y, big, fontsize=17, fontweight="bold", color=ACCENT, va="center")
    fig.text(0.86, y, small, fontsize=10, color=MUTED, va="center", linespacing=1.3)

# (b) error along the rollouts
fig.text(0.03, 0.34, "b   Error stays at the jitter floor while the atoms move", fontsize=12.5, fontweight="bold",
         color=INK)
panels = [
    (elastic, "Elastic loading: rollout from the undeformed cell", 2),
    (slip, "First slip and recovery: rollout from increment 170", 3),
]
for i, (data, title, col) in enumerate(panels):
    ax = fig.add_axes([0.06 + 0.48 * i, 0.08, 0.42, 0.21])
    t = data[:, 0]
    ax.plot(t, data[:, col], color=MUTED, lw=2, ls=(0, (4, 2)),
            label="MD: displacement since start" if col == 2 else "MD: non-affine displacement since start")
    ax.plot(t, data[:, 1], color=ACCENT, lw=2, marker="o", ms=4.5, label="AtomGraphNet: position error")
    ax.axhline(FLOOR, color=RULE, lw=1.2, ls=":", zorder=0)
    ax.text(t[-1], FLOOR - 0.03, "jitter floor", ha="right", va="top", fontsize=9, color=MUTED)
    ax.set_ylim(0, 1.3)
    ax.set_xlim(t[0] - 3 if i else 0, t[-1] + 3)
    ax.set_xlabel("loading increment")
    ax.grid(axis="y", color=RULE, lw=0.8)
    ax.set_title(f"{title}, {len(t)} steps", fontsize=10.5, color=MUTED, loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    if i == 0:
        ax.set_ylabel("RMS over atoms (Å)")

out = os.path.join(os.path.dirname(__file__), "..", "gnn_vs_md.png")
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", os.path.abspath(out))
