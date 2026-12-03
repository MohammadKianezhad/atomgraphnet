"""Draws docs/overview.png: pipeline, one processor layer and the training recipe."""

import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import CLASS_COLORS, CLASS_NAMES, INK, MUTED, PANEL, RULE, ACCENT, setup

setup()
W, H = 16.0, 9.0
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, fc=PANEL, ec=RULE, lw=1.2, r=0.12, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(x0, y0, x1, y1, color=MUTED, lw=1.6, style="-|>", ms=14, z=3, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms,
                                 color=color, lw=lw, zorder=z, linestyle=ls, shrinkA=0, shrinkB=0))


def text(x, y, s, size=11, color=INK, weight="normal", ha="left", va="center", **kw):
    kw.setdefault("zorder", 6)
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)


# ----------------------------------------------------------------------------- header
text(0.45, 8.55, "AtomGraphNet", 26, weight="bold")
text(0.47, 8.08, "A graph neural network surrogate for atomistic deformation, with experts routed by local "
     "crystal structure", 13.5, MUTED)

stats = [("2,600", "MD load paths"), ("820k", "MD frames"), ("4,000", "atoms per cell"),
         ("15", "message-passing layers"), ("12", "experts per layer"), ("Multi-GPU", "DDP + mixed precision")]
cw, gap, x0 = 2.43, 0.12, 0.45
for i, (big, small) in enumerate(stats):
    x = x0 + i * (cw + gap)
    box(x, 6.98, cw, 0.86, fc="white", ec=RULE)
    text(x + 0.2, 7.56, big, 17, ACCENT, "bold")
    text(x + 0.2, 7.18, small, 10.5, MUTED)

# ----------------------------------------------------------------------------- pipeline
stages = [
    ("Reference MD", ["LAMMPS, aluminium (EAM), 300 K", "tension, compression, shear", "up to 400 increments per path"]),
    ("Thermal smoothing", ["path-weighted moving average", "removes atomic vibration", "keeps slip events sharp"]),
    ("Atoms as a graph", ["bonds ≤ 3.5 Å, periodic cell", "33 node and 4 edge features", "structure class per atom"]),
    ("Mixture-of-experts GNN", ["encoder, 15 processor layers,", "decoder; experts chosen by", "structure class (zoom below)"]),
    ("Autoregressive rollout", ["predicts every displacement a", "few increments ahead, feeds", "it back; repeats to the end"]),
]
sw, sg, sy, sh = 2.86, 0.22, 4.92, 1.72
for i, (title, lines) in enumerate(stages):
    x = 0.45 + i * (sw + sg)
    hl = i == 3
    box(x, sy, sw, sh, fc="#EEF3FA" if hl else PANEL, ec=ACCENT if hl else RULE, lw=1.8 if hl else 1.2)
    ax.add_patch(plt.Circle((x + 0.34, sy + sh - 0.34), 0.19, color=ACCENT, zorder=4))
    text(x + 0.34, sy + sh - 0.345, str(i + 1), 11, "white", "bold", ha="center")
    text(x + 0.64, sy + sh - 0.34, title, 12.5 if len(title) < 21 else 11.0, weight="bold")
    for k, line in enumerate(lines):
        text(x + 0.2, sy + sh - 0.82 - 0.29 * k, line, 10.5, MUTED)
    if i < 4:
        arrow(x + sw + 0.03, sy + sh / 2, x + sw + sg - 0.03, sy + sh / 2, ms=12)


# connector from stage 4 to the layer panel
x4 = 0.45 + 3 * (sw + sg) + sw / 2
xz = 0.45 + 10.15 - 0.9   # lands on the processor-layer panel
ax.plot([x4, x4, xz, xz], [sy - 0.02, 4.74, 4.74, 4.58], color=ACCENT, lw=1.3, ls=(0, (3, 3)), zorder=2)
arrow(xz, 4.62, xz, 4.56, color=ACCENT, lw=1.3, ms=12)

# ----------------------------------------------------------------------------- processor layer
px, py, pw, ph = 0.45, 0.35, 10.15, 4.2
box(px, py, pw, ph, fc="white", ec=RULE)
text(px + 0.3, py + ph - 0.35, "Inside step 4: one processor layer (repeated 15 times)", 13, weight="bold")
text(px + 0.3, py + ph - 0.72, "Each bond and each atom is updated by the expert that matches the local structure "
     "of the atoms involved.", 10.5, MUTED)

# class legend with CSP thresholds
ly = py + ph - 1.2
labels = ["CSP ≤ 0.25 Å²", "CSP 0.25-1 Å²", "CSP > 1 Å²"]
for k in range(3):
    lx = px + 0.4 + k * 3.1
    ax.add_patch(plt.Circle((lx, ly), 0.11, color=CLASS_COLORS[k], zorder=4))
    text(lx + 0.22, ly, CLASS_NAMES[k], 10.5, weight="bold")
    text(lx + 0.22 + [1.05, 0.88, 0.62][k], ly, labels[k], 9.5, MUTED)
ax.plot([px + 0.3, px + pw - 0.3], [ly - 0.38, ly - 0.38], color=RULE, lw=1)

# edge update: inputs -> 3x3 experts
st = ly - 0.75                        # section titles
text(px + 0.4, st, "Edge update", 11.5, weight="bold")
for k, c in enumerate([MUTED, CLASS_COLORS[0], CLASS_COLORS[2]]):
    yy = st - 0.55 - 0.4 * k
    box(px + 0.4, yy - 0.13, 0.26, 0.26, fc=c, ec="none", r=0.05)
    text(px + 0.8, yy, ["bond features", "source atom", "destination atom"][k], 10, MUTED)
arrow(px + 2.35, st - 0.95, px + 2.8, st - 0.95)
cs = 0.31
gx, gy = px + 2.95, st - 0.95 - 1.5 * cs - 0.05
for i in range(3):
    for j in range(3):
        sel = (i, j) == (0, 2)
        xx, yy = gx + j * (cs + 0.05), gy + (2 - i) * (cs + 0.05)
        ax.add_patch(FancyBboxPatch((xx, yy), cs, cs, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=CLASS_COLORS[i] if sel else "white", ec=CLASS_COLORS[i],
                                    lw=2.2 if sel else 1.3, zorder=4))
        ax.add_patch(FancyBboxPatch((xx + cs * 0.52, yy + 0.03), cs * 0.4, cs * 0.17, boxstyle="square,pad=0",
                                    fc=CLASS_COLORS[j], ec="none", zorder=5))
text(gx + 0.53, gy + 1.28, "9 edge experts", 10, MUTED, ha="center")
text(gx + 0.53, gy - 0.25, "row: source class, mark: destination class", 8.8, MUTED, ha="center")
arrow(gx + 1.2, st - 0.95, gx + 1.65, st - 0.95)
text(gx + 1.8, st - 0.82, r"$e_{ij} \leftarrow e_{ij} + E_{c_i c_j}(e_{ij}, h_i, h_j)$", 12.5)
text(gx + 1.8, st - 1.2, "expert of the class pair, residual", 9.5, MUTED)

# node update
nx0 = px + 7.45
ax.plot([nx0 - 0.3, nx0 - 0.3], [py + 0.75, st + 0.2], color=RULE, lw=1)
text(nx0, st, "Node update", 11.5, weight="bold")
for k in range(3):
    sel = k == 2
    ax.add_patch(FancyBboxPatch((nx0, st - 0.62 - 0.36 * k), 1.0, 0.28, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=CLASS_COLORS[k] if sel else "white", ec=CLASS_COLORS[k], lw=2.2 if sel else 1.3,
                                zorder=4))
    text(nx0 + 0.5, st - 0.48 - 0.36 * k, f"expert {k + 1}", 9.5, "white" if sel else CLASS_COLORS[k], "bold",
         ha="center")
text(nx0 + 1.2, st - 0.84, "3 node experts,\none per class", 9.5, MUTED, linespacing=1.3)
text(nx0, st - 1.63, r"$h_i \leftarrow h_i + N_{c_i}(\Sigma_j\, e_{ji},\ h_i)$", 12.5)
text(nx0, st - 1.99, "sum over incoming bonds;\nexpert of the atom's class, residual", 9.5, MUTED, linespacing=1.3)

text(px + 0.4, py + 0.25, "Routing is fixed by class by default; a learned gate is optional.", 9.5, MUTED)

# ----------------------------------------------------------------------------- training recipe
tx, tw = 10.85, 4.7
box(tx, py, tw, ph, fc="white", ec=RULE)
text(tx + 0.3, py + ph - 0.35, "Training designed for long rollouts", 13, weight="bold")
items = [
    ("Random strides", "transitions of 3-9 increments, the step\nsizes the model meets during rollout"),
    ("Event oversampling", "from the first dislocation until a void\nopens: walked 45 times; elastic part twice"),
    ("Drift correction", "random-walk noise on input positions;\ntargets point back to the true path"),
    ("Physics-aware loss", "non-crystalline atoms weighted 6×, plus\na local Green-Lagrange strain term"),
]
for k, (head, body) in enumerate(items):
    yy = py + ph - 0.95 - 0.88 * k
    ax.add_patch(plt.Circle((tx + 0.42, yy - 0.05), 0.07, color=ACCENT, zorder=4))
    text(tx + 0.62, yy, head, 11, weight="bold")
    text(tx + 0.62, yy - 0.38, body, 9.6, MUTED, linespacing=1.35)

out = os.path.join(os.path.dirname(__file__), "..", "overview.png")
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", os.path.abspath(out))
