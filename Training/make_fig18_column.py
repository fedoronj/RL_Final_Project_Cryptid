"""
make_fig18_column.py - Single-column (AAAI, 3.3 in) version of fig 18.

Reads report_figures/results_aware.csv (written by `make_report_figures.py aware`),
so no evaluations are re-run. Writes fig18_aware_model_comparison_col.{pdf,png}.
Run from the project folder:  python Training/make_fig18_column.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "report_figures"
COL_W = 3.3                                   # inches, AAAI \columnwidth

# same palette / style as make_report_figures.py
BLUE, ORANGE = "#257de0", "#f47230"
GRAY_DARK = "#6e6e6e"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "axes.axisbelow": True, "hatch.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.dpi": 300,
})

OPPS = ["argmax", "greedy", "mixed", "random"]
OPP_LABELS = ["vs. 3 argmax", "vs. 3 greedy", "vs. 3 mixed", "vs. 3 random"]
SERIES = [("-", "Argmax", "Argmax bot", GRAY_DARK, "//////"),
          ("-", "Aware argmax", "Aware argmax bot", GRAY_DARK, None),
          ("PPO (plain beliefs)", "PPO", "PPO, plain beliefs", BLUE, None),
          ("PPO (aware beliefs)", "PPO", "PPO, aware beliefs", ORANGE, None)]


def main():
    with open(OUT / "results_aware.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["setups"].startswith("test")]

    def pick(model, player, opp, key):
        return float(next(r[key] for r in rows if r["model"] == model
                          and r["player"] == player and r["opponents"] == opp))

    fig, ax = plt.subplots(figsize=(COL_W - 0.42, 2.9))
    y = np.arange(len(OPPS)) * 1.0
    h = 0.19
    for k, (model, player, label, color, hatch) in enumerate(SERIES):
        pos = y + (k - (len(SERIES) - 1) / 2) * (h + 0.01)
        vals = [pick(model, player, o, "win") for o in OPPS]
        errs = [pick(model, player, o, "ci") for o in OPPS]
        ax.barh(pos, vals, h, label=label, linewidth=0.8, hatch=hatch,
                color="white" if hatch else color, edgecolor=color if hatch else "white")
        ax.errorbar(vals, pos, xerr=errs, fmt="none", ecolor=TEXT2, elinewidth=0.7, capsize=1.5)
        for p_, v, e in zip(pos, vals, errs):
            ax.text(v + e + 0.015, p_, f"{v:.0%}", ha="left", va="center", fontsize=6.5, color=TEXT)
    ax.set_yticks(y, OPP_LABELS)
    ax.invert_yaxis()                             # argmax (the headline group) on top
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.12)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Win rate on 500 unseen setups (1,000 games per bar)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=2,
              handlelength=1.4, columnspacing=1.0, borderaxespad=0.2)
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig18_aware_model_comparison_col.{ext}")
    plt.close(fig)
    print("wrote fig18_aware_model_comparison_col")


if __name__ == "__main__":
    main()
