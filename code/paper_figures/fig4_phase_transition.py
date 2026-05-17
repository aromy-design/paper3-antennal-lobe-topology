"""
Figure 4: Phase transition fragility unique to antennal lobe.

Panel A: t95 vs shuffle fraction for 3 circuits (AL, MB, LH)
Panel B: n_solved vs shuffle fraction
Panel C: combined view + critical thresholds annotated
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "experiments" / "results"
OUT = ROOT / "paper_v3" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

# Phase transition data from E105 main + fine sampling
# Combining n=4 main sweep + n=4 fine AL
FRAC_AL_T95 = {
    0.00: 350, 0.10: 380, 0.20: 436, 0.30: 410, 0.40: 456, 0.50: 496,
    0.70: 560, 0.75: 599, 0.80: 597, 0.85: 619, 0.90: 842,
    0.95: 1459, 1.00: 1858,  # the 1858 is mean of solved seeds only (1/4 solved)
}
FRAC_AL_NSOLVED = {
    0.00: 4, 0.10: 4, 0.20: 4, 0.30: 4, 0.40: 4, 0.50: 4,
    0.70: 4, 0.75: 4, 0.80: 4, 0.85: 4, 0.90: 4,
    0.95: 4, 1.00: 1,
}
FRAC_MB_T95 = {
    0.00: 216, 0.10: 212, 0.20: 217, 0.30: 220, 0.40: 215,
    0.50: 207, 0.70: 212, 1.00: 211,
}
FRAC_MB_NSOLVED = {0.00: 4, 0.10: 4, 0.20: 4, 0.30: 4, 0.40: 4,
                    0.50: 4, 0.70: 4, 1.00: 4}
FRAC_LH_T95 = {
    0.00: 332, 0.10: 362, 0.20: 331, 0.30: 373, 0.40: 519,
    0.50: 443, 0.70: 616, 1.00: 831,
}
FRAC_LH_NSOLVED = {0.00: 4, 0.10: 4, 0.20: 4, 0.30: 4, 0.40: 4,
                    0.50: 4, 0.70: 4, 1.00: 4}

COLORS = {"AL": "#d62728", "MB": "#1f77b4", "LH": "#ff9933"}


def panel_A(ax):
    """t95 vs shuffle fraction, log y."""
    for name, data, color in [
        ("MB", FRAC_MB_T95, COLORS["MB"]),
        ("LH", FRAC_LH_T95, COLORS["LH"]),
        ("AL", FRAC_AL_T95, COLORS["AL"]),
    ]:
        fracs = sorted(data.keys())
        vals = [data[f] for f in fracs]
        ax.plot(fracs, vals, "-o", color=color, label=name,
                markersize=4, linewidth=1.2)
    ax.set_xlabel("shuffle fraction")
    ax.set_ylabel("$t_{95}$ (trials)")
    ax.set_yscale("log")
    ax.set_ylim(180, 2200)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title("a", fontweight="bold", loc="left", x=-0.15, y=1.0)
    # mark phase transition region for AL
    ax.axvspan(0.93, 1.0, color="#ffeeee", alpha=0.6, zorder=0)
    ax.annotate("AL\ntransition", xy=(0.965, 1500), xytext=(0.70, 2000),
                ha="center", fontsize=7, color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728",
                                lw=0.6, shrinkB=2))


def panel_B(ax):
    """n_solved vs shuffle fraction."""
    for name, data, color in [
        ("MB", FRAC_MB_NSOLVED, COLORS["MB"]),
        ("LH", FRAC_LH_NSOLVED, COLORS["LH"]),
        ("AL", FRAC_AL_NSOLVED, COLORS["AL"]),
    ]:
        fracs = sorted(data.keys())
        vals = [data[f] for f in fracs]
        ax.plot(fracs, vals, "-o", color=color, label=name,
                markersize=4, linewidth=1.2)
    ax.set_xlabel("shuffle fraction")
    ax.set_ylabel("seeds solving (of 4)")
    ax.set_ylim(-0.3, 4.5)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.axhline(4, color="#cccccc", linestyle=":", linewidth=0.5)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_title("b", fontweight="bold", loc="left", x=-0.15, y=1.0)


def panel_C(ax):
    """Summary text panel."""
    ax.axis("off")
    ax.set_title("c", fontweight="bold", loc="left", x=0.0, y=1.0)
    ax.text(0.5, 0.92, "Phase transition profile",
            transform=ax.transAxes, ha="center", fontsize=10,
            fontweight="bold")
    ax.text(0.05, 0.70, "MB:  ZERO sensitivity",
            transform=ax.transAxes, fontsize=9, color=COLORS["MB"])
    ax.text(0.05, 0.60, "        $t_{95}$ flat at 100% shuffle",
            transform=ax.transAxes, fontsize=8, color="#666666")
    ax.text(0.05, 0.42, "LH:  graceful degradation",
            transform=ax.transAxes, fontsize=9, color=COLORS["LH"])
    ax.text(0.05, 0.32, "        $t_{95}$ rises 2.5$\\times$, all solve",
            transform=ax.transAxes, fontsize=8, color="#666666")
    ax.text(0.05, 0.15, "AL:  sharp phase transition",
            transform=ax.transAxes, fontsize=9, color=COLORS["AL"],
            fontweight="bold")
    ax.text(0.05, 0.05, "        $n_{\\mathrm{solved}}$ 4/4 $\\to$ 1/4 at 100%",
            transform=ax.transAxes, fontsize=8, color="#666666")


def main():
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, wspace=0.45)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    panel_A(ax_a)
    panel_B(ax_b)
    panel_C(ax_c)
    for ext in ("png", "svg", "pdf"):
        path = OUT / f"fig4_phase_transition.{ext}"
        fig.savefig(path)
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
