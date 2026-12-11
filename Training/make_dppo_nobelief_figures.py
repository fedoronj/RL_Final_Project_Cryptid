"""
make_dppo_nobelief_figures.py - Figures/table for the no-belief DPPO proof of concept
(Training/logs/run_dppo_nobelief.sh): fixed C_H in {0.001, 0.01, 0.05} vs DPPO,
3 seeds each, 4 players, random opponents, no belief input and no belief bias.

Reads the TensorBoard logs under RUNS_ROOT (Cryptid-4p-nb-*) and the evaluation logs
in Training/logs/eval_4p_nb_*.log. Writes to report_figures/:
  fig19_nobelief_dppo_training  - training win rate, policy entropy, C_H (mean of 3 seeds)
  fig20_nobelief_dppo_eval      - win rate on 500 unseen boards vs random / mixed opponents
  results_dppo_nobelief.csv / results_dppo_nobelief_table.tex

Run from the project folder:  python Training/make_dppo_nobelief_figures.py
"""

import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Cryptid import RUNS_ROOT  # noqa: E402

LOGS = Path(__file__).resolve().parent / "logs"
OUT = ROOT / "report_figures"
SEEDS = [1, 2, 3]
BIN = 25_000                     # env steps per point on the training curves

# fixed categorical order (reference palette slots 1-4); DPPO takes slot 1
CONFIGS = [  # (run name, label, color)
    ("dppo", "DPPO (C_H from 0.01)", "#257de0"),
    ("fixed0.001", "Fixed C_H = 0.001", "#f47230"),
    ("fixed0.01", "Fixed C_H = 0.01", "#00b894"),
    ("fixed0.05", "Fixed C_H = 0.05", "#f2a600"),
]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
GRAY_LIGHT, GRAY_DARK = "#c4c4c4", "#6e6e6e"
FULL_W = 6.5

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.5, "legend.frameon": False, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def steps_fmt(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f"{x / 1e6:g}M" if x >= 1e6 else (f"{x / 1e3:g}k" if x else "0")))
    ax.set_xlabel("Environment steps")


def pct_fmt(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def run_dir(name, seed):
    runs = sorted(RUNS_ROOT.glob(f"Cryptid-4p-nb-{name}__ppo__{seed}__*"),
                  key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f"no run Cryptid-4p-nb-{name} seed {seed} under {RUNS_ROOT}")
    return runs[-1]


def load(run):
    ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
    ea.Reload()
    return {t: (np.array([e.step for e in ea.Scalars(t)]),
                np.array([e.value for e in ea.Scalars(t)]))
            for t in ea.Tags()["scalars"]}


def binned(steps, values, edges):
    idx = np.digitize(steps, edges) - 1
    return np.array([values[idx == i].mean() if (idx == i).any() else np.nan
                     for i in range(len(edges) - 1)])


def training_curves():
    """Per config: dict of tag -> (centers, array seeds x bins)."""
    out = {}
    for name, _, _ in CONFIGS:
        data = [load(run_dir(name, s)) for s in SEEDS]
        last = min(d["charts/episodic_return"][0].max() for d in data)
        edges = np.arange(0, last + BIN, BIN)
        centers = (edges[:-1] + edges[1:]) / 2
        curves = {}
        for key, tag, f in [("win", "charts/episodic_return", lambda v: (v > 0).astype(float)),
                            ("entropy", "losses/entropy", lambda v: v),
                            ("c_h", "charts/ent_coef", lambda v: v)]:
            curves[key] = (centers, np.stack([binned(d[tag][0], f(d[tag][1]), edges) for d in data]))
        out[name] = curves
    return out


def fig_training(curves):
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.4))
    panels = [("win", "Training win rate"), ("entropy", "Policy entropy (nats)"),
              ("c_h", "Entropy coefficient C_H")]
    for ax, (key, title) in zip(axes, panels):
        for name, label, color in CONFIGS:
            x, ys = curves[name][key]
            m = np.nanmean(ys, axis=0)
            ax.fill_between(x, np.nanmin(ys, axis=0), np.nanmax(ys, axis=0),
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(x, m, color=color, label=label, lw=2 if name == "dppo" else 1.5)
        ax.set_title(title, loc="left")
        steps_fmt(ax)
    pct_fmt(axes[0])
    axes[2].set_yscale("log")
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig19_nobelief_dppo_training")


LINE = re.compile(r"^(\S+)\s+win\s+([\d.]+)%.*agent moves\s+([\d.]+)\s+total turns\s+([\d.]+)")


def parse_eval(path):
    res = {}
    for line in Path(path).read_text().splitlines():
        m = LINE.match(line)
        if m:
            res[m.group(1)] = (float(m.group(2)) / 100, float(m.group(3)), float(m.group(4)))
    return res


def evaluations():
    """config -> opp -> list of per-seed (win, moves, turns); plus baselines."""
    ev = {name: {opp: [parse_eval(LOGS / f"eval_4p_nb_{name}_s{s}_vs_{opp}.log")["ppo"]
                       for s in SEEDS] for opp in ("random", "mixed")}
          for name, _, _ in CONFIGS}
    base = {opp: parse_eval(LOGS / f"eval_4p_nb_baselines_vs_{opp}.log") for opp in ("random", "mixed")}
    return ev, base


def ci(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n)


def fig_eval(ev, base, games):
    opps = [("random", "3 random opponents"), ("mixed", "3 mixed opponents")]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.6))
    width = 0.19
    for j, (name, label, color) in enumerate(CONFIGS):
        for i, (opp, _) in enumerate(opps):
            wins = np.array([w for w, _, _ in ev[name][opp]])
            m = wins.mean()
            x = i + (j - 1.5) * width
            ax.bar(x, m, width - 0.02, color=color, label=label if i == 0 else None)
            ax.errorbar(x, m, yerr=ci(m, games * len(SEEDS)), fmt="none", ecolor=TEXT2,
                        elinewidth=0.8, capsize=2)
            ax.scatter(np.full(len(wins), x), wins, s=8, color=TEXT2, zorder=3, linewidths=0)
            ax.text(x, m + ci(m, games * len(SEEDS)) + 0.02, f"{m:.0%}", ha="center",
                    va="bottom", fontsize=7, color=TEXT)
    for i, (opp, _) in enumerate(opps):
        for bname, ls in (("random", ":"), ("greedy", "--")):
            if bname in base[opp]:
                y = base[opp][bname][0]
                ax.hlines(y, i - 2.2 * width, i + 2.2 * width, color=GRAY_DARK, lw=1, ls=ls)
                ax.text(i + 2.25 * width, y, f"{bname} bot {y:.0%}", fontsize=7, color=TEXT2,
                        va="center", ha="left")
    ax.set_xticks(range(len(opps)), [t for _, t in opps])
    ax.set_xlim(-0.5, len(opps) - 0.15)
    ax.set_ylim(0, 1)
    pct_fmt(ax)
    ax.set_ylabel("Win rate, 500 unseen boards")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.15))
    save(fig, "fig20_nobelief_dppo_eval")


def write_table(curves, ev, games):
    rows = []
    for name, label, _ in CONFIGS:
        x, w = curves[name]["win"]
        auc = np.nanmean(w, axis=1)                       # mean training win rate over the run
        final = np.nanmean(w[:, -4:], axis=1)              # last 100k steps
        _, ent = curves[name]["entropy"]
        _, ch = curves[name]["c_h"]
        r = np.array([v[0] for v in ev[name]["random"]])
        mx = np.array([v[0] for v in ev[name]["mixed"]])
        rows.append({
            "config": label,
            "c_h_final": f"{np.nanmean(ch[:, -1]):.4f}",
            "entropy_final": f"{np.nanmean(ent[:, -1]):.2f}",
            "train_win_mean": f"{auc.mean():.3f}", "train_win_mean_sd": f"{auc.std(ddof=1):.3f}",
            "train_win_final": f"{final.mean():.3f}", "train_win_final_sd": f"{final.std(ddof=1):.3f}",
            "test_vs_random": f"{r.mean():.3f}", "test_vs_random_sd": f"{r.std(ddof=1):.3f}",
            "test_vs_mixed": f"{mx.mean():.3f}", "test_vs_mixed_sd": f"{mx.std(ddof=1):.3f}",
            "seeds": len(SEEDS), "games_per_seed": games,
        })
    with open(OUT / "results_dppo_nobelief.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    pc = lambda v, sd: f"{float(v) * 100:.1f} $\\pm$ {float(sd) * 100:.1f}"
    tex = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
           "Entropy setting & final $C_H$ & final entropy & train win (mean) & train win (last 100k)"
           " & test vs random & test vs mixed \\\\", "\\midrule"]
    for r in rows:
        tex.append(f"{r['config'].replace('C_H', '$C_H$')} & {r['c_h_final']} & {r['entropy_final']} & "
                   f"{pc(r['train_win_mean'], r['train_win_mean_sd'])} & "
                   f"{pc(r['train_win_final'], r['train_win_final_sd'])} & "
                   f"{pc(r['test_vs_random'], r['test_vs_random_sd'])} & "
                   f"{pc(r['test_vs_mixed'], r['test_vs_mixed_sd'])} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "results_dppo_nobelief_table.tex").write_text("\n".join(tex) + "\n")
    print("wrote results_dppo_nobelief.csv / _table.tex")
    for r in rows:
        print(r)


if __name__ == "__main__":
    curves = training_curves()
    fig_training(curves)
    ev, base = evaluations()
    fig_eval(ev, base, games=1000)
    write_table(curves, ev, games=1000)
