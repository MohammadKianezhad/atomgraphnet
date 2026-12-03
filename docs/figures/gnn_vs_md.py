"""Draws docs/gnn_vs_md.png and docs/gnn_new_paths.png: autoregressive rollouts against the reference MD.

Usage: python gnn_vs_md.py DATA_DIR POTENTIAL

DATA_DIR holds one folder per load path, named X<i>_Y<j>_XY<k>, each with
  md/   the raw MD frames at the rolled-out increments (dump.<t>.lammpstrj) and the MD output
        Results_ijk.stress (virial stress, GPa) and Results_ijk.F (deformation gradient), one row per increment
  gnn/  the frames written by one rollout from the undeformed cell (gnn_b/ for a second rollout)

The rollouts come from an earlier, compact version of the network (3 message-passing layers, hidden
size 128, no experts or structure classes, 27 node features, bonds up to 7 Angstrom) trained on three
load paths of a 1,372-atom aluminium cell. The rollout feeds back the predicted positions; the written
frames carry Gaussian noise of 0.08-0.10 Angstrom per coordinate, which stands in for thermal vibration
at 300 K so that their stress can be compared with the stress of the raw MD frames.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from atomgraphnet.features import centrosymmetry  # noqa: E402
from atomgraphnet.geometry import lattice_vectors  # noqa: E402
from atomgraphnet.io import read_dump  # noqa: E402
from eam_stress import EAM  # noqa: E402
from style import ACCENT, INK, MUTED, RULE, setup  # noqa: E402

data_dir, potential = sys.argv[1:3]
TRAINED = ["X3_Y7_XY-8", "X3_Y7_XY-7", "X3_Y7_XY-6"]
PATHS = ["X3_Y7_XY-8", "X3_Y7_XY-6"]                      # the two training paths that were rolled out
NEW = ["X3_Y4_XY0", "X3_Y6_XY-8", "X3_Y7_XY-4", "X3_Y7_XY-5", "X3_Y7_XY5", "X3_Y7_XY8"]
SNAPS = [165, 307, 330, 347]                              # increments of path 1 drawn in panel b
CSP_DEFECT = 4.0                                          # A^2: slip planes, stacking faults, void surfaces
COMP = [("σ_yy", 1, ACCENT), ("σ_xx", 0, "#D08C1F"), ("σ_xy", 3, "#2E8B6E")]
setup()
eam = EAM(potential)
cache = os.path.join(data_dir, "stress_cache.npz")
stored = dict(np.load(cache)) if os.path.exists(cache) else {}


def frame(path):
    s = read_dump(path)
    a, b, c, o = lattice_vectors(s.bounds)
    return s, np.stack([a, b, c]), o


def evaluate(case, run):
    """Per rolled-out frame: increment, GNN stress (6), GNN defect fraction, MD stress (6), MD defect fraction."""
    key = f"{case}/{run}"
    if key not in stored:
        d = os.path.join(data_dir, case, run)
        rows = []
        for t in sorted(int(n.split(".")[1]) for n in os.listdir(d) if n.startswith("dump.")):
            row = [t]
            for src in (d, os.path.join(data_dir, case, "md")):
                s, C, o = frame(os.path.join(src, f"dump.{t}.lammpstrj"))
                row += list(eam.stress(s.positions - o, C, np.ones(len(s.positions), int)))   # every atom is Al
                row.append(float((centrosymmetry(s.positions, *C).numpy() > CSP_DEFECT).mean()))
            rows.append(row)
        stored[key] = np.array(rows)
        np.savez(cache, **stored)
    return stored[key]


def md_curves(case):
    d = os.path.join(data_dir, case, "md")
    return np.loadtxt(os.path.join(d, "Results_ijk.stress")), np.loadtxt(os.path.join(d, "Results_ijk.F"))


def label(case):
    i, j, k = (int(p.lstrip("XY")) for p in case.split("_"))
    return f"F_xx = {1 + 0.025 * i:.3f}, F_yy = {1 + 0.025 * j:.3f}, F_xy = {0.025 * k:+.3f}"


def failure(t, syy):
    """First increment after the peak at which the stress has fallen below 60% of it."""
    p = int(np.argmax(syy))
    below = np.nonzero(syy[p:] < 0.6 * syy[p])[0]
    return t[p + below[0]] if len(below) else None


def r2(pred, true):
    return 1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum()


def stress_panel(ax, case, runs, components=COMP, size=4.6, labels=True):
    S, F = md_curves(case)
    e = 100 * (F[:, 1] - 1)
    for name, c, col in components:
        ax.plot(e, S[:, c], color=col, lw=1.5, alpha=0.9, zorder=2)
    for run in runs:
        R = evaluate(case, run)
        eg = 100 * (F[R[:, 0].astype(int) - 1, 1] - 1)
        for name, c, col in components:
            ax.plot(eg, R[:, 1 + c], "o", ms=size, mfc=col, mec="white", mew=0.7, zorder=3)
    if labels:
        for name, c, col in components:
            ax.text(e[-1] + 0.4, S[-15:, c].mean(), name.replace("σ_", "σ"), color=col, fontsize=10.5,
                    fontweight="bold", va="center")
    ax.axhline(0, color=RULE, lw=0.8, zorder=0)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_xlim(0, e[-1] + (2.4 if labels else 0.6))
    return S, F


# ============================================================================= figure 1: training paths
fig = plt.figure(figsize=(16, 10.2))
fig.text(0.03, 0.963, "Rollout against the reference simulation", fontsize=17, fontweight="bold", color=INK)
fig.text(0.03, 0.932, "From the undeformed cell to past failure, the network is fed only its own predictions "
         "(36-43 steps of 5-14 increments). Earlier, compact version of the model: 3 message-passing layers, "
         "no experts,\n1,372-atom aluminium cell, trained on three load paths with F_xy from -0.20 to -0.15; "
         "both paths shown here are among them.", fontsize=11, color=MUTED, linespacing=1.45, va="top")

# --- a: stress along the two rolled-out training paths
fig.text(0.03, 0.845, "a   Stress along two load paths: elastic loading, slip, hardening, failure",
         fontsize=12.5, fontweight="bold", color=INK)
summary = []
for p, case in enumerate(PATHS):
    ax = fig.add_axes([0.055 + 0.315 * p, 0.535, 0.255, 0.27])
    S, F = stress_panel(ax, case, ["gnn"])
    R = evaluate(case, "gnn")
    t = R[:, 0].astype(int)
    md_at = S[t - 1]
    summary.append((R, md_at, F, S, t))
    ax.set_title(f"Path {p + 1}:  {label(case)}", fontsize=10, color=MUTED, loc="left")
    ax.set_ylim(-1.7, 10.6)
    ax.set_xlabel("strain ε_yy = F_yy − 1 (%)")
    if p == 0:
        ax.set_ylabel("stress (GPa)")
        for n, ts in enumerate(SNAPS, 1):
            r = R[R[:, 0] == ts][0]
            x = 100 * (F[ts - 1, 1] - 1)
            ax.annotate(str(n), (x, r[2]), xytext=(x + (0.9 if n < 3 else 0.7), r[2] + (1.3 if n != 2 else 1.6)),
                        fontsize=9.5, fontweight="bold", color="white", ha="center", va="center",
                        bbox=dict(boxstyle="circle,pad=0.22", fc=INK, ec="none"),
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.9), zorder=5)
handles = [Line2D([], [], color=MUTED, lw=1.6, label="reference MD"),
           Line2D([], [], ls="", marker="o", ms=6, mfc=MUTED, mec="white", label="AtomGraphNet rollout")]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.715, 0.855), ncol=2, frameon=False, fontsize=10.5)

# headline numbers
normal_r2 = min(r2(R[:, 1 + c], m[:, c]) for R, m, *_ in summary for c in (0, 1))
gnn = np.concatenate([R[:, [1, 2, 4]] for R, *_ in summary])
ref = np.concatenate([m[:, [0, 1, 3]] for _, m, *_ in summary])
rmse = np.sqrt(((gnn - ref) ** 2).mean())
peak = max(S[:, 1].max() for *_, S, _ in summary)
# failure is located at the rollout's frames, so compare with MD sampled at the same increments
same_step = all(failure(t, R[:, 2]) == failure(t, m[:, 1]) for R, m, F, S, t in summary)
facts = [
    (f"R² ≥ {normal_r2:.3f}", "normal stresses σ_xx and\nσ_yy, both paths"),
    (f"{rmse:.2f} GPa", f"RMS error, all three\ncomponents; MD σ_yy\npeaks at {peak:.1f} GPa"),
    ("same step" if same_step else "different step", "failure falls between the\nsame two frames as in MD"),
    (f"{max(len(R) for R, *_ in summary)} steps", "autoregressive, no MD\ninput after the first frame"),
]
for k, (big, small) in enumerate(facts):
    y = 0.755 - 0.07 * k
    fig.text(0.725, y, big, fontsize=16, fontweight="bold", color=ACCENT, va="center")
    fig.text(0.858, y, small, fontsize=9.8, color=MUTED, va="center", linespacing=1.25)

# --- b: atomic structure along path 1
fig.text(0.03, 0.445, "b   Atoms with centrosymmetry above "
         f"{CSP_DEFECT:.0f} Å² along path 1: slip planes, stacking faults and the surfaces of the void that opens at failure",
         fontsize=12.5, fontweight="bold", color=INK)
case = PATHS[0]
md_dir, gnn_dir = (os.path.join(data_dir, case, x) for x in ("md", "gnn"))
F1 = summary[0][2]
cmap = plt.get_cmap("Reds")
for n, ts in enumerate(SNAPS):
    for row, (name, d) in enumerate((("MD", md_dir), ("AtomGraphNet", gnn_dir))):
        s, C, o = frame(os.path.join(d, f"dump.{ts}.lammpstrj"))
        csp = centrosymmetry(s.positions, *C).numpy()
        pos = (((s.positions - o) @ np.linalg.inv(C)) % 1.0) @ C
        ax = fig.add_axes([0.065 + 0.15 * n, 0.215 - 0.195 * row, 0.16, 0.18], projection="3d")
        m = csp > CSP_DEFECT
        ax.scatter(*pos[~m].T, s=1.2, c="#C9D3DE", alpha=0.25, linewidths=0, depthshade=False)
        ax.scatter(*pos[m].T, s=5, c=np.clip(csp[m], 4, 20), cmap=cmap, vmin=0, vmax=20, linewidths=0,
                   depthshade=False)
        corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ C
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    ax.plot(*corners[[i, j]].T, color=RULE, lw=0.7)
        ax.view_init(elev=16, azim=-62)
        ax.set_box_aspect(np.ptp(corners, axis=0))
        ax.set_axis_off()
        ax.text2D(0.5, 0.0, f"{100 * m.mean():.0f}% of atoms", transform=ax.transAxes, ha="center",
                  fontsize=9, color=MUTED)
        if row == 0:
            ax.text2D(0.5, 1.02, f"{n + 1}", transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5,
                      fontweight="bold", color="white", bbox=dict(boxstyle="circle,pad=0.22", fc=INK, ec="none"))
            ax.text2D(0.5, 0.93, f"ε_yy = {100 * (F1[ts - 1, 1] - 1):.1f}%", transform=ax.transAxes,
                      ha="center", fontsize=9.5, color=MUTED)
        if n == 0:
            fig.text(0.04, 0.305 - 0.195 * row, name, fontsize=11.5, fontweight="bold", color=INK, rotation=90,
                     va="center", ha="center")

# defect fraction along path 1
ax = fig.add_axes([0.725, 0.07, 0.24, 0.29])
R, m, F, S, t = summary[0]
e = 100 * (F[t - 1, 1] - 1)
ax.plot(e, 100 * R[:, 14], color=MUTED, lw=1.6, label="reference MD")
ax.plot(e, 100 * R[:, 7], "o", ms=4.6, mfc=ACCENT, mec="white", mew=0.7, label="AtomGraphNet")
ax.set_xlabel("strain ε_yy = F_yy − 1 (%)")
ax.set_ylabel("atoms in defects (%)")
ax.set_title("Defect atoms along path 1, at the rollout's increments", fontsize=10, color=MUTED, loc="left")
ax.grid(axis="y", color=RULE, lw=0.6)
ax.legend(frameon=False, fontsize=9.5, loc="upper left")
ax.set_xlim(0, e[-1] + 0.5)

out = os.path.join(os.path.dirname(__file__), "..", "gnn_vs_md.png")
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", os.path.abspath(out))

# ============================================================================= figure 2: new load paths
fig = plt.figure(figsize=(16, 6.2))
fig.text(0.03, 0.945, "Load paths outside the training set", fontsize=16, fontweight="bold", color=INK)
fig.text(0.03, 0.885, "Same model, every rollout saved on a path it was not trained on (all with F_xx = 1.075; two "
         "rollouts on the last path). Training paths: F_yy = 1.175, F_xy = -0.20 to -0.15.\nElastic loading, "
         "slip and hardening are followed on every path; failure comes early when the shear is smaller, and is "
         "missed when the shear changes sign.", fontsize=11, color=MUTED, va="top", linespacing=1.45)
for n, case in enumerate(NEW):
    ax = fig.add_axes([0.045 + 0.16 * n, 0.13, 0.13, 0.57])
    runs = sorted(r for r in os.listdir(os.path.join(data_dir, case)) if r.startswith("gnn"))
    S, F = stress_panel(ax, case, runs, components=COMP[:1], size=3.8, labels=False)
    i, j, k = (int(p.lstrip("XY")) for p in case.split("_"))
    ax.set_title(f"F_yy = {1 + 0.025 * j:.3f}\nF_xy = {0.025 * k:+.3f}", fontsize=10, color=INK, loc="left")
    ax.set_ylim(-0.5, 12)
    ax.set_xlabel("ε_yy (%)")
    if n == 0:
        ax.set_ylabel("σ_yy (GPa)")
    R = evaluate(case, runs[0])
    t = R[:, 0].astype(int)
    tm, tg = failure(np.arange(1, len(S) + 1), S[:, 1]), failure(t, R[:, 2])
    if tm is None:
        note = f"R² = {r2(R[:, 2], S[t - 1, 1]):.2f}"
    elif tg is None:
        note = "failure not reproduced"
    else:
        note = f"fails at {100 * (F[tg - 1, 1] - 1):.1f}%\n(MD {100 * (F[tm - 1, 1] - 1):.1f}%)"
    ax.text(0.04, 0.97, note, transform=ax.transAxes, fontsize=9.5, color=MUTED, va="top", linespacing=1.3)
fig.legend(handles=handles[:1] + [Line2D([], [], ls="", marker="o", ms=6, mfc=ACCENT, mec="white",
                                          label="AtomGraphNet rollout")],
           loc="upper right", bbox_to_anchor=(0.985, 0.965), ncol=2, frameon=False, fontsize=10.5)
out = os.path.join(os.path.dirname(__file__), "..", "gnn_new_paths.png")
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", os.path.abspath(out))
