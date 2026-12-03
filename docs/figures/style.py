"""Shared colours and fonts for the documentation figures."""

import matplotlib as mpl

INK = "#1F2933"
MUTED = "#5B6773"
RULE = "#D5DCE4"
PANEL = "#F6F8FA"
ACCENT = "#1F5FA8"

# structure classes: crystalline, distorted, defect
CLASS_NAMES = ["crystalline", "distorted", "defect"]
CLASS_COLORS = ["#4C83C4", "#E3A126", "#C0392B"]


def setup():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    })
