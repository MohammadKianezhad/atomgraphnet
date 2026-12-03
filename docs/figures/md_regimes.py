"""Draws docs/md_regimes.png from one reference MD load path.

Usage: python md_regimes.py RAW_DIR SMOOTH_DIR
RAW_DIR holds the raw LAMMPS dumps and Results_ijk.stress / Results_ijk.F of the load path,
SMOOTH_DIR the smoothed dumps (dump.<t>.lammpstrj, t = 1..400).
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from atomgraphnet.features import centrosymmetry, csp_classes  # noqa: E402
from atomgraphnet.geometry import lattice_vectors  # noqa: E402
from atomgraphnet.io import read_dump  # noqa: E402
from style import CLASS_COLORS, CLASS_NAMES, INK, MUTED, RULE, setup  # noqa: E402

raw_dir, smooth_dir = sys.argv[1], sys.argv[2]
setup()


def classes(snap):
    a, b, c, _ = lattice_vectors(snap.bounds)
    return csp_classes(centrosymmetry(snap.positions, a, b, c)).argmax(1).numpy()


def wrapped(snap):
    a, b, c, o = lattice_vectors(snap.bounds)
    cell = np.stack([a, b, c])
    frac = (snap.positions - o) @ np.linalg.inv(cell)
    return (frac % 1.0) @ cell


# ----------------------------------------------------------------------------- data
stress = np.loadtxt(os.path.join(raw_dir, "Results_ijk.stress"))       # GPa, per increment
F = np.loadtxt(os.path.join(raw_dir, "Results_ijk.F"))[:, :6]           # accumulated F
strain = 100 * (F[:, 1] - 1)                                            # F_yy - 1 in percent
n = len(stress)

cache = os.path.join(smooth_dir, "class_fractions.npy")
if os.path.exists(cache):
    frac = np.load(cache)
else:
    frac = np.zeros((n, 3))
    for t in range(1, n + 1):
        frac[t - 1] = np.bincount(classes(read_dump(os.path.join(smooth_dir, f"dump.{t}.lammpstrj"))), minlength=3) / 4000
    np.save(cache, frac)

# ----------------------------------------------------------------------------- figure
fig = plt.figure(figsize=(16, 8.2))
fig.text(0.03, 0.955, "Reference simulation: one load path", fontsize=17, fontweight="bold", color=INK)
fig.text(0.03, 0.915, "4,000-atom aluminium cell at 300 K under combined tension and shear "
         "(F_yy = 1.2 and simple shear F_xy = 0.2 at the end), 400 increments", fontsize=11.5, color=MUTED)


def atoms(ax, snap, title, subtitle):
    pos, cls = wrapped(snap), classes(snap)
    order = np.argsort(cls)  # draw defects last
    size = np.array([3, 9, 12])[cls[order]]
    alpha = np.where(cls[order] == 0, 0.25, 0.95)
    col = np.array(CLASS_COLORS)[cls[order]]
    ax.scatter(*pos[order].T, s=size, c=col, alpha=None, linewidths=0, depthshade=False)
    ax.collections[-1].set_alpha(None)
    ax.collections[-1].set_facecolors([(*plt.matplotlib.colors.to_rgb(cc), aa) for cc, aa in zip(col, alpha)])
    ax.view_init(elev=18, azim=-58)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.text2D(0.5, 0.93, title, transform=ax.transAxes, ha="center", fontsize=12.5, fontweight="bold", color=INK)
    ax.text2D(0.5, -0.02, subtitle, transform=ax.transAxes, ha="center", fontsize=10.5, color=MUTED)
    return cls


# (a) raw vs smoothed, same increment
T_EVENT = 175
fig.text(0.03, 0.85, "a   Smoothing exposes the defect structure", fontsize=12.5, fontweight="bold", color=INK)
raw = read_dump(os.path.join(raw_dir, f"dump.{T_EVENT}.lammpstrj"))
smooth = read_dump(os.path.join(smooth_dir, f"dump.{T_EVENT}.lammpstrj"))
ax_raw = fig.add_axes([0.01, 0.24, 0.21, 0.6], projection="3d")
c_raw = atoms(ax_raw, raw, "Raw MD", "")
ax_sm = fig.add_axes([0.21, 0.24, 0.21, 0.6], projection="3d")
c_sm = atoms(ax_sm, smooth, "Smoothed", "")
for ax, c in ((ax_raw, c_raw), (ax_sm, c_sm)):
    ax.text2D(0.5, 0.0, f"{100 * np.mean(c == 0):.0f}% of atoms crystalline", transform=ax.transAxes,
              ha="center", fontsize=10.5, color=MUTED)
fig.text(0.215, 0.165, f"Increment {T_EVENT}, at the first slip event. Thermal vibration makes almost every atom "
         "look\ndistorted; after smoothing, the crystal is clean and the slip plane stands out.",
         ha="center", fontsize=10, color=MUTED, linespacing=1.4)

# legend
for k in range(3):
    fig.text(0.075 + 0.1 * k, 0.09, "\u25CF", va="center", fontsize=15, color=CLASS_COLORS[k])
    fig.text(0.088 + 0.1 * k, 0.09, CLASS_NAMES[k], va="center", fontsize=10.5, color=INK)

# (b) stress response and structure along the path
fig.text(0.47, 0.85, "b   Elastic loading, slip and recovery, failure", fontsize=12.5, fontweight="bold", color=INK)
ax_s = fig.add_axes([0.5, 0.36, 0.47, 0.25])
ax_f = fig.add_axes([0.5, 0.09, 0.47, 0.2], sharex=ax_s)
ax_s.plot(strain, stress[:, 1], color=INK, lw=2, label=r"$\sigma_{yy}$")
ax_s.plot(strain, stress[:, 3], color=MUTED, lw=2, ls=(0, (4, 2)), label=r"$\sigma_{xy}$")
ax_s.set_ylabel("stress (GPa)")
ax_s.grid(axis="y", color=RULE, lw=0.8)
ax_s.legend(frameon=False, loc="upper left", fontsize=11)
plt.setp(ax_s.get_xticklabels(), visible=False)

ax_f.stackplot(strain, frac[:, 0] * 100, frac[:, 1] * 100, frac[:, 2] * 100, colors=CLASS_COLORS, alpha=0.9,
               linewidth=0)
ax_f.set_ylim(0, 100)
ax_f.set_ylabel("atoms (%)")
ax_f.set_xlabel(r"applied stretch $F_{yy} - 1$ (%), with equal shear")
ax_f.set_xlim(strain[0], strain[-1])

# snapshots along the path
picks = [(100, "elastic"), (175, "first slip"), (250, "recovered lattice"), (400, "failure")]
for i, (t, label) in enumerate(picks):
    x = strain[t - 1]
    for ax in (ax_s, ax_f):
        ax.axvline(x, color=RULE, lw=1, zorder=0)
    ax_s.plot(x, stress[t - 1, 1], "o", ms=7, mfc="white", mec=INK, mew=1.6, zorder=5)
    inset = fig.add_axes([0.5 + i * 0.122, 0.62, 0.11, 0.2], projection="3d")
    atoms(inset, read_dump(os.path.join(smooth_dir, f"dump.{t}.lammpstrj")), "", "")
    inset.text2D(0.5, 1.0, label, transform=inset.transAxes, ha="center", fontsize=10.5, color=INK,
                 fontweight="bold")
    inset.text2D(0.5, 0.9, f"increment {t}", transform=inset.transAxes, ha="center", fontsize=9, color=MUTED)

out = os.path.join(os.path.dirname(__file__), "..", "md_regimes.png")
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", os.path.abspath(out))
