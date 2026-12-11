"""
make_report_figures.py - Build the report figures and tables in report_figures/.

Reads the TensorBoard logs of two runs and re-runs the evaluations so every
number in the figures can be regenerated:
  MAIN_RUN  - PPO trained on 5,000 generated setups (the real result)
  MEMO_RUN  - PPO trained on only setup01/setup02 (memorisation example)

Outputs (PDF for LaTeX, PNG for previewing) plus results.csv / results_table.tex.
Run from the project folder:  python Training/make_report_figures.py
Negated-clue figures (11-13) need their own process:
  python Training/make_report_figures.py negated
"""

import csv
import os
import sys
from pathlib import Path

# "negated" mode needs negated clues on before Board is imported (it fixes the clue list)
if sys.argv[1:] == ["negated"]:
    os.environ["CRYPTID_NEGATED"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from Belief import compute_beliefs                              # noqa: E402
from Cryptid import Cryptid, RUNS_ROOT, SETUPS_ROOT             # noqa: E402
from evaluate import play                                       # noqa: E402
from Player import (ArgmaxSearchPlayer, AwareArgmaxPlayer, GreedyBayesianPlayer,  # noqa: E402
                    PPOPlayer, RandomPlayer)

RUNS = RUNS_ROOT
MAIN_RUN = RUNS / "Cryptid-3p__ppo__1__1795989497"
MEMO_RUN = RUNS / "CartPole-v1__ppo__1__1795985796"   # 2-setup run (old default name)
MIXED_RUN = RUNS / "Cryptid-3p-mixed__ppo__1__1795991910"  # continued from MAIN_RUN, mixed opponents
MIXED_GAMES = 1000
NEG_RUN1 = RUNS / "Cryptid-3p-mixed-neg__ppo__1__1796072939"  # negated clues, 500k from scratch, mixed opp.
NEG_RUN2 = RUNS / "Cryptid-3p-mixed-neg__ppo__1__1796075852"  # +750k continued from NEG_RUN1
AA_RUN = RUNS / "Cryptid-4p-antiargmax__ppo__1__1796491116"    # 4p, 200k boards, 60% argmax seats
OLD4P_RUN = RUNS / "Cryptid-4p-ent-fixed0.01__ppo__1__1796258981"  # 4p, 5,000 boards, no argmax
AA_POOL = SETUPS_ROOT / "setups_4p_large"                          # AA_RUN's 200k training boards
# same as AA_RUN but --aware-beliefs; newest such run (only one is expected)
AWARE_RUN = max(RUNS.glob("Cryptid-4p-aware__ppo__*"), key=lambda p: p.stat().st_mtime, default=None)
OUT = ROOT / "report_figures"
GAMES = 500

# ---- style: reference palette (light), thin marks, recessive axes -----------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3
GRAY_LIGHT, GRAY_DARK = "#c4c4c4", "#6e6e6e"            # baselines (not learned agents)
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
FULL_W = 6.5                                  # inches, LaTeX \textwidth (1in margins)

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


# ---- TensorBoard data ---------------------------------------------------------
def load(run):
    ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
    ea.Reload()
    return {t: (np.array([e.step for e in ea.Scalars(t)]),
                np.array([e.value for e in ea.Scalars(t)]))
            for t in ea.Tags()["scalars"]}


def rolling(x, w):
    w = max(1, min(w, len(x)))
    c = np.cumsum(np.insert(x.astype(float), 0, 0.0))
    return (c[w:] - c[:-w]) / w


def episode_curve(data, tag, window, transform=lambda v: v, max_points=2000):
    s, v = data[tag]
    order = np.argsort(s, kind="stable")
    s, v = s[order], transform(v[order])
    r = rolling(v, window)
    s = s[window - 1:] if len(v) >= window else s[-1:]
    stride = max(1, len(r) // max_points)
    return s[::stride], r[::stride]


# ---- figures from training logs ----------------------------------------------
def fig_learning_curve(main):
    s, w = episode_curve(main, "charts/episodic_return", 500, lambda v: (v > 0).astype(float))
    fig, ax = plt.subplots(figsize=(FULL_W, 2.6))
    ax.axhline(1 / 3, color=REF, lw=1, ls="--")
    ax.text(s[-1], 1 / 3 + 0.02, "chance (1 of 3 players)", color=TEXT2, ha="right", va="bottom", fontsize=8)
    ax.plot(s, w, color=BLUE)
    ax.set_ylim(0, 1); pct_fmt(ax); steps_fmt(ax)
    ax.set_ylabel("Win rate (rolling 500 games)")
    ax.set_title("PPO win rate during training vs. two random opponents", loc="left")
    save(fig, "fig1_learning_curve")


def fig_episode_length(main):
    s, l = episode_curve(main, "charts/episodic_length", 500)
    fig, ax = plt.subplots(figsize=(FULL_W, 2.4))
    ax.plot(s, l, color=BLUE)
    ax.set_ylim(0, None); steps_fmt(ax)
    ax.set_ylabel("Agent moves per game\n(rolling 500 games)")
    ax.set_title("Games get shorter as the agent learns to locate the cryptid", loc="left")
    save(fig, "fig2_episode_length")


def fig_diagnostics(main):
    panels = [("losses/entropy", "Policy entropy"),
              ("losses/value_loss", "Value loss"),
              ("losses/explained_variance", "Explained variance"),
              ("losses/approx_kl", "Approximate KL")]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.0), sharex=True)
    for ax, (tag, title) in zip(axes.ravel(), panels):
        s, v = main[tag]
        r = rolling(np.nan_to_num(v), 20)
        ax.plot(s[19:], r, color=BLUE)
        ax.set_title(title, loc="left")
        steps_fmt(ax)
        if ax not in axes[1]:
            ax.set_xlabel("")
    fig.suptitle("PPO training diagnostics (rolling mean of 20 updates)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig3_training_diagnostics")


def fig_memorisation_curves(main, memo):
    sm, wm = episode_curve(memo, "charts/episodic_return", 500, lambda v: (v > 0).astype(float))
    s, w = episode_curve(main, "charts/episodic_return", 500, lambda v: (v > 0).astype(float))
    fig, ax = plt.subplots(figsize=(FULL_W, 2.6))
    ax.plot(sm, wm, color=ORANGE, label="2 setups")
    ax.plot(s, w, color=BLUE, label="5,000 setups")
    ax.text(sm[-1], wm[-1] - 0.04, "2 setups", color=TEXT, ha="right", va="top")
    ax.text(s[-1] + 15000, w[-1], "5,000 setups", color=TEXT, ha="left", va="center")
    ax.set_ylim(0, 1.05); pct_fmt(ax); steps_fmt(ax)
    ax.set_ylabel("Training win rate\n(rolling 500 games)")
    ax.set_title("Training win rate: 2 setups (memorised) vs. 5,000 setups", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.08))
    save(fig, "fig4_memorisation_training_curves")


# ---- evaluation ---------------------------------------------------------------
def wins(engine, player, opponent):
    r, m, t = play(engine, player, opponent, GAMES)
    p = (r > 0).mean()
    return {"win": p, "ci": 1.96 * np.sqrt(p * (1 - p) / len(r)),
            "moves": m.mean(), "turns": t.mean(), "games": len(r)}


def run_evaluations():
    test = Cryptid(3, setups_dir=SETUPS_ROOT / "setups_test")
    train = Cryptid(3)                                   # SETUPS_ROOT/setups (5,000)
    two = Cryptid(3)
    two.setup_files = [f for f in two.setup_files if f.stem in ("setup01", "setup02")]

    main_pt, memo_pt = MAIN_RUN / "agent.pt", MEMO_RUN / "agent.pt"
    rows = []

    def add(experiment, model, player_name, player, engine, setups, opponent):
        res = wins(engine, player, opponent)
        rows.append({"experiment": experiment, "model": model, "player": player_name,
                     "setups": setups, "opponents": opponent, **res})
        print(f"  {experiment:13s} {player_name:7s} {setups:26s} vs {opponent:6s}: "
              f"{res['win']:.1%} +/- {res['ci']:.1%}")

    for opp in ("random", "greedy"):
        add("baselines", "5000-setup PPO", "PPO", PPOPlayer(test, main_pt), test, "test (500, unseen)", opp)
        add("baselines", "-", "Random", RandomPlayer(seed=0), test, "test (500, unseen)", opp)
        add("baselines", "-", "Greedy", GreedyBayesianPlayer(test, seed=0), test, "test (500, unseen)", opp)

    add("generalisation", "2-setup PPO", "PPO", PPOPlayer(two, memo_pt), two, "training boards", "random")
    add("generalisation", "2-setup PPO", "PPO", PPOPlayer(test, memo_pt), test, "unseen boards", "random")
    add("generalisation", "5000-setup PPO", "PPO", PPOPlayer(train, main_pt), train, "training boards", "random")
    add("generalisation", "5000-setup PPO", "PPO", PPOPlayer(test, main_pt), test, "unseen boards", "random")
    return rows


def bars(ax, groups, series, values, cis, colors, labels):
    x = np.arange(len(groups))
    width = 0.36
    for k, (vals, errs, color, label) in enumerate(zip(values, cis, colors, labels)):
        pos = x + (k - (len(values) - 1) / 2) * (width + 0.02)
        ax.bar(pos, vals, width, color=color, label=label, edgecolor="white", linewidth=1)
        ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=2)
        for p, v, e in zip(pos, vals, errs):
            ax.text(p, v + e + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.28); ax.set_yticks(np.linspace(0, 1, 6)); pct_fmt(ax)
    ax.tick_params(axis="x", length=0)


def fig_baselines(rows):
    players = ["Random", "PPO", "Greedy"]
    get = lambda opp, key: [next(r[key] for r in rows if r["experiment"] == "baselines"
                                 and r["player"] == p and r["opponents"] == opp) for p in players]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.8))
    bars(ax, ["Random player", "PPO agent", "Greedy Bayesian"], None,
         [get("random", "win"), get("greedy", "win")],
         [get("random", "ci"), get("greedy", "ci")],
         [BLUE, ORANGE], ["vs. 2 random opponents", "vs. 2 greedy opponents"])
    ax.axhline(1 / 3, color=REF, lw=1, ls="--")
    ax.text(ax.get_xlim()[1], 1 / 3 + 0.015, "chance", color=TEXT2, ha="right", va="bottom", fontsize=8)
    ax.set_ylabel("Win rate on 500 unseen setups")
    ax.set_title("Evaluation on held-out setups (95% confidence intervals)", loc="left")
    ax.legend(loc="upper left", ncols=2)
    save(fig, "fig5_evaluation_baselines")


def fig_generalisation(rows):
    models = ["2-setup PPO", "5000-setup PPO"]
    get = lambda setups, key: [next(r[key] for r in rows if r["experiment"] == "generalisation"
                                    and r["model"] == m and r["setups"] == setups) for m in models]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.8))
    bars(ax, ["Trained on 2 setups", "Trained on 5,000 setups"], None,
         [get("training boards", "win"), get("unseen boards", "win")],
         [get("training boards", "ci"), get("unseen boards", "ci")],
         [BLUE, ORANGE], ["boards seen in training", "unseen boards"])
    ax.axhline(1 / 3, color=REF, lw=1, ls="--")
    ax.text(ax.get_xlim()[1], 1 / 3 + 0.015, "chance", color=TEXT2, ha="right", va="bottom", fontsize=8)
    ax.set_ylabel("Win rate vs. 2 random opponents")
    ax.set_title("Memorisation vs. generalisation: win rate on seen and unseen boards", loc="left")
    ax.legend(loc="upper left", ncols=2)
    save(fig, "fig6_generalisation")


def fig_initial_belief():
    eng = Cryptid(3, setups_dir=SETUPS_ROOT / "setups_test")
    top = []
    for f in eng.setup_files:
        st = eng.new_game(seed=0, setup=f.stem)
        for p in range(3):
            o = eng.observation(st, p)
            top.append(compute_beliefs(o["board_obj"], o["tokens_raw"],
                                       o["own_clue_id"], p)["target_probs"].max())
    top = np.array(top)
    fig, ax = plt.subplots(figsize=(FULL_W, 2.4))
    ax.hist(top, bins=np.linspace(0, 1, 21), color=BLUE, edgecolor="white", linewidth=1)
    certain = np.mean(top > 0.999)
    ax.text(0.02, ax.get_ylim()[1] * 0.92,
            f"{certain:.0%} of player/setup pairs know the\ncryptid's hex for certain before any move",
            ha="left", va="top", fontsize=8, color=TEXT)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Highest posterior probability of any hex at the start of the game")
    ax.set_ylabel("Player/setup pairs")
    ax.set_title(f"Initial Bayesian belief on {len(eng.setup_files)} test setups (3 seats each)", loc="left")
    save(fig, "fig7_initial_belief")
    return top


# ---- mixed-opponent run (continued training) ---------------------------------
def fig_mixed_win_by_opponents(mixed):
    fig, ax = plt.subplots(figsize=(FULL_W, 2.8))
    series = [("0_greedy", "2 random opponents", BLUE),
              ("1_greedy", "1 greedy + 1 random", ORANGE),
              ("2_greedy", "2 greedy opponents", AQUA)]
    ends = []
    for key, label, color in series:
        s, v = episode_curve(mixed, f"win_by_opponents/{key}", 1000)
        ax.plot(s, v, color=color, label=label)
        ends.append([s[-1], v[-1], label])
    # direct labels at line ends, nudged apart so close lines don't collide
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.06)
    for x_end, y, label in ends:
        ax.text(x_end + 8000, y, label, color=TEXT, ha="left", va="center", fontsize=8)
    last = max(e[0] for e in ends)
    ax.set_ylim(0, 1); pct_fmt(ax); steps_fmt(ax)
    ax.set_xlim(0, last * 1.3)                          # room for direct labels
    ax.set_xticks(np.arange(0, np.ceil(last / 100000) * 100000 + 1, 100000))
    ax.set_ylabel("Win rate (rolling 1,000 games)")
    ax.set_title("Continued training vs. mixed opponents: win rate by opponent mix", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.55))
    save(fig, "fig8_mixed_win_by_opponents")


def fig_two_phase_diagnostics(main, mixed):
    offset = main["charts/episodic_return"][0].max()
    panels = [("losses/explained_variance", "Critic explained variance"),
              ("losses/entropy", "Policy entropy")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.6))
    for ax, (tag, title) in zip(axes, panels):
        for log, shift, color, label in [(main, 0, BLUE, "Phase 1: random opponents"),
                                         (mixed, offset, ORANGE, "Phase 2: mixed opponents")]:
            s, v = log[tag]
            r = rolling(np.nan_to_num(v), 20)
            ax.plot(s[19:] + shift, r, color=color, label=label)
        ax.axvline(offset, color=REF, lw=1, ls="--")
        ax.set_title(title, loc="left")
        steps_fmt(ax)
    fig.suptitle("Training diagnostics across both phases (rolling mean of 20 updates)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, fontsize=8)
    save(fig, "fig9_two_phase_diagnostics")


def _row(model, player, setups, opp, r, m, t):
    p = (r > 0).mean()
    return {"experiment": "mixed", "model": model, "player": player, "setups": setups,
            "opponents": opp, "win": p, "ci": 1.96 * np.sqrt(p * (1 - p) / len(r)),
            "moves": m.mean(), "turns": t.mean(), "games": len(r)}


def run_mixed_evaluations():
    test = Cryptid(3, setups_dir=SETUPS_ROOT / "setups_test")
    train = Cryptid(3)
    main_pt, mixed_pt = MAIN_RUN / "agent.pt", MIXED_RUN / "agent.pt"
    rows = []
    players = [("Random", lambda e: RandomPlayer(seed=0), "-"),
               ("PPO", lambda e: PPOPlayer(e, main_pt), "PPO (random opp.)"),
               ("PPO", lambda e: PPOPlayer(e, mixed_pt), "PPO (+ mixed opp.)"),
               ("Greedy", lambda e: GreedyBayesianPlayer(e, seed=0), "-")]
    for opp in ("random", "mixed", "greedy"):
        for name, make, model in players:
            rows.append(_row(model, name, "test (500, unseen)", opp,
                             *play(test, make(test), opp, MIXED_GAMES)))
            print(f"  {model:20s} {name:7s} vs {opp:6s}: {rows[-1]['win']:.1%}")
    rows.append(_row("PPO (+ mixed opp.)", "PPO", "training boards", "greedy",
                     *play(train, PPOPlayer(train, mixed_pt), "greedy", MIXED_GAMES)))
    print(f"  mixed model on training boards vs greedy: {rows[-1]['win']:.1%}")
    return rows


def fig_model_comparison(rows):
    opps = ["random", "mixed", "greedy"]
    labels = ["vs. 2 random", "vs. mixed\n(each seat 50% greedy)", "vs. 2 greedy"]
    series = [("-", "Random", "Random player", GRAY_LIGHT),
              ("PPO (random opp.)", "PPO", "PPO, trained vs. random", BLUE),
              ("PPO (+ mixed opp.)", "PPO", "PPO, + mixed-opponent training", ORANGE),
              ("-", "Greedy", "Greedy Bayesian", GRAY_DARK)]

    def pick(model, player, opp, key):
        return next(r[key] for r in rows if r["model"] == model and r["player"] == player
                    and r["opponents"] == opp and r["setups"].startswith("test"))

    fig, ax = plt.subplots(figsize=(FULL_W, 3.0))
    x = np.arange(len(opps)); width = 0.2
    for k, (model, player, label, color) in enumerate(series):
        pos = x + (k - 1.5) * (width + 0.01)
        vals = [pick(model, player, o, "win") for o in opps]
        errs = [pick(model, player, o, "ci") for o in opps]
        ax.bar(pos, vals, width, color=color, label=label, edgecolor="white", linewidth=1)
        ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=2)
        for p_, v, e in zip(pos, vals, errs):
            ax.text(p_, v + e + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x, labels); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.3); ax.set_yticks(np.linspace(0, 1, 6)); pct_fmt(ax)
    ax.set_ylabel(f"Win rate on unseen setups\n({MIXED_GAMES} games per bar)")
    ax.set_title("Effect of continued training against mixed opponents (95% CIs)", loc="left")
    ax.legend(loc="upper right", ncols=2, fontsize=7)
    save(fig, "fig10_model_comparison")


# ---- tables -------------------------------------------------------------------
def write_tables(rows, stem="results", label="tab:results", games=GAMES):
    with open(OUT / f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{llllrr}", r"\toprule",
             r"Model & Player & Setups & Opponents & Win rate & Moves \\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['model']} & {r['player']} & {r['setups']} & {r['opponents']} & "
                     f"{100 * r['win']:.1f}\\% $\\pm$ {100 * r['ci']:.1f} & {r['moves']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{Win rates over {games} games each (95\% confidence intervals). "
              r"Moves = agent moves per game.}", rf"\label{{{label}}}", r"\end{table}"]
    (OUT / f"{stem}_table.tex").write_text("\n".join(lines))
    print(f"wrote {stem}.csv, {stem}_table.tex")


def main_mixed():
    main_log, mixed_log = load(MAIN_RUN), load(MIXED_RUN)
    fig_mixed_win_by_opponents(mixed_log)
    fig_two_phase_diagnostics(main_log, mixed_log)
    print("running mixed-opponent evaluations...")
    rows = run_mixed_evaluations()
    fig_model_comparison(rows)
    write_tables(rows, stem="results_mixed", label="tab:results_mixed", games=MIXED_GAMES)


# ---- negated clues (48 clue types) -------------------------------------------
OPP_LABELS = ["vs. 2 random", "vs. mixed\n(each seat 50% greedy)", "vs. 2 greedy"]


def grouped_bars(ax, series, ylabel, title):
    """series: list of (label, color, hatch, vals, errs), one bar per opponent type."""
    x = np.arange(3); width = 0.2
    for k, (label, color, hatch, vals, errs) in enumerate(series):
        pos = x + (k - (len(series) - 1) / 2) * (width + 0.01)
        ax.bar(pos, vals, width, label=label, linewidth=1,
               color="white" if hatch else color, edgecolor=color if hatch else "white", hatch=hatch)
        ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=2)
        for p_, v, e in zip(pos, vals, errs):
            ax.text(p_, v + e + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x, OPP_LABELS); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.3); ax.set_yticks(np.linspace(0, 1, 6)); pct_fmt(ax)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper right", ncols=2, fontsize=7)


def fig_negated_learning_curve(log1, log2):
    offset = log1["charts/episodic_return"][0].max()
    fig, ax = plt.subplots(figsize=(FULL_W, 2.8))
    series = [("0_greedy", "2 random opponents", BLUE),
              ("1_greedy", "1 greedy + 1 random", ORANGE),
              ("2_greedy", "2 greedy opponents", AQUA)]
    ends = []
    for key, label, color in series:
        s1, v1 = episode_curve(log1, f"win_by_opponents/{key}", 1000)
        s2, v2 = episode_curve(log2, f"win_by_opponents/{key}", 1000)
        ax.plot(np.concatenate([s1, s2 + offset]), np.concatenate([v1, v2]), color=color, label=label)
        ends.append([s2[-1] + offset, v2[-1], label])
    ends.sort(key=lambda e: e[1])                       # direct labels, nudged apart
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.06)
    for x_end, y, label in ends:
        ax.text(x_end + 15000, y, label, color=TEXT, ha="left", va="center", fontsize=8)
    last = max(e[0] for e in ends)
    ax.axvline(offset, color=REF, lw=1, ls="--")
    ax.text(offset + 12000, 0.97, "continued training\n(learning rate reset)",
            color=TEXT2, ha="left", va="top", fontsize=8)
    ax.set_ylim(0, 1); pct_fmt(ax); steps_fmt(ax)
    ax.set_xlim(0, last * 1.28)
    ax.set_xticks(np.arange(0, last + 1, 200000))
    ax.set_ylabel("Win rate (rolling 1,000 games)")
    ax.set_title("Negated clues: PPO training win rate by opponent mix", loc="left")
    save(fig, "fig11_negated_learning_curve")


def run_negated_evaluations():
    test = Cryptid(3, setups_dir=SETUPS_ROOT / "setups_neg_test")
    pt1, pt2 = NEG_RUN1 / "agent.pt", NEG_RUN2 / "agent.pt"
    players = [("Random", lambda e: RandomPlayer(seed=0), "-"),
               ("PPO", lambda e: PPOPlayer(e, pt1), "PPO (500k)"),
               ("PPO", lambda e: PPOPlayer(e, pt2), "PPO (1.25M)"),
               ("Greedy", lambda e: GreedyBayesianPlayer(e, seed=0), "-")]
    rows = []
    for opp in ("random", "mixed", "greedy"):
        for name, make, model in players:
            r = _row(model, name, "negated test (500, unseen)", opp,
                     *play(test, make(test), opp, MIXED_GAMES))
            r["experiment"] = "negated"
            rows.append(r)
            print(f"  {model:12s} {name:7s} vs {opp:6s}: {r['win']:.1%}")
    return rows


def _pick(rows, model, player, key):
    return [next(r[key] for r in rows if r["model"] == model and r["player"] == player
                 and r["opponents"] == o) for o in ("random", "mixed", "greedy")]


def fig_negated_model_comparison(rows):
    series = [(label, color, None, _pick(rows, m, p, "win"), _pick(rows, m, p, "ci"))
              for m, p, label, color in [("-", "Random", "Random player", GRAY_LIGHT),
                                         ("PPO (500k)", "PPO", "PPO, 500k steps", BLUE),
                                         ("PPO (1.25M)", "PPO", "PPO, 1.25M steps", ORANGE),
                                         ("-", "Greedy", "Greedy Bayesian", GRAY_DARK)]]
    fig, ax = plt.subplots(figsize=(FULL_W, 3.0))
    grouped_bars(ax, series, f"Win rate on unseen negated setups\n({MIXED_GAMES} games per bar)",
                 "Negated clues: evaluation on held-out setups (95% CIs)")
    save(fig, "fig12_negated_model_comparison")


def fig_standard_vs_negated(neg_rows):
    """Best PPO and greedy: standard clues (results_mixed.csv) vs. negated clues."""
    with open(OUT / "results_mixed.csv", newline="") as f:
        std = [dict(r, win=float(r["win"]), ci=float(r["ci"])) for r in csv.DictReader(f)
               if r["setups"].startswith("test")]
    series = [(label, color, hatch, _pick(rows, m, p, "win"), _pick(rows, m, p, "ci"))
              for rows, m, p, label, color, hatch in [
                  (std, "PPO (+ mixed opp.)", "PPO", "PPO, standard clues", BLUE, None),
                  (neg_rows, "PPO (1.25M)", "PPO", "PPO, negated clues", BLUE, "////"),
                  (std, "-", "Greedy", "Greedy, standard clues", GRAY_DARK, None),
                  (neg_rows, "-", "Greedy", "Greedy, negated clues", GRAY_DARK, "////")]]
    fig, ax = plt.subplots(figsize=(FULL_W, 3.0))
    grouped_bars(ax, series, f"Win rate on unseen setups\n({MIXED_GAMES} games per bar)",
                 "Standard vs. negated clues: best PPO agent and greedy baseline (95% CIs)")
    save(fig, "fig13_standard_vs_negated")


def main_negated():
    from Board import NEGATED
    assert NEGATED, "run as: python Training/make_report_figures.py negated"
    fig_negated_learning_curve(load(NEG_RUN1), load(NEG_RUN2))
    print("running negated-clue evaluations...")
    rows = run_negated_evaluations()
    fig_negated_model_comparison(rows)
    fig_standard_vs_negated(rows)
    write_tables(rows, stem="results_negated", label="tab:results_negated", games=MIXED_GAMES)


# ---- 4 players: large board pool + argmax opponents ---------------------------
def fig_antiargmax_learning_curve(log):
    """Training win rate grouped by the number of argmax opponents (0-3)."""
    # no "chance" line: CryptidEnv.reset() redraws games an opponent wins before the
    # agent's first move, so a 4-player game is not a 25% coin flip for the agent
    fig, ax = plt.subplots(figsize=(FULL_W, 2.8))
    series = [(0, "no argmax opponents", BLUE), (1, "1 argmax opponent", ORANGE),
              (2, "2 argmax opponents", AQUA), (3, "3 argmax opponents", GRAY_DARK)]
    ends = []
    for n, label, color in series:
        keys = [k for k in log if k.startswith("win_by_opponents/") and k.endswith(f"_{n}_argmax")]
        merged = (np.concatenate([log[k][0] for k in keys]), np.concatenate([log[k][1] for k in keys]))
        s, v = episode_curve({"m": merged}, "m", 5000)
        ax.plot(s, v, color=color, label=label)
        ends.append([s[-1], v[-1], label])
    ends.sort(key=lambda e: e[1])                       # direct labels, nudged apart
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.06)
    for x_end, y, label in ends:
        ax.text(x_end + 30000, y, label, color=TEXT, ha="left", va="center", fontsize=8)
    last = max(e[0] for e in ends)
    ax.set_ylim(0, 1); pct_fmt(ax); steps_fmt(ax)
    ax.set_xlim(0, last * 1.27)
    ax.set_xticks(np.arange(0, np.ceil(last / 500000) * 500000 + 1, 500000))
    ax.set_ylabel("Win rate (rolling 5,000 games)")
    ax.set_title("4 players, 200k boards: training win rate by number of argmax opponents", loc="left")
    save(fig, "fig14_antiargmax_learning_curve")


def run_antiargmax_evaluations():
    test = Cryptid(4, setups_dir=SETUPS_ROOT / "setups_test_4p")
    old_train = Cryptid(4)                               # SETUPS_ROOT/setups_4p (5,000)
    new_train = Cryptid(4, setups_dir=AA_POOL)           # 200k
    old_pt, new_pt = OLD4P_RUN / "agent.pt", AA_RUN / "agent.pt"
    rows = []

    def add(model, player_name, player, engine, setups, opp):
        r = _row(model, player_name, setups, opp, *play(engine, player, opp, MIXED_GAMES))
        r["experiment"] = "antiargmax"
        rows.append(r)
        print(f"  {model:22s} {player_name:7s} {setups:24s} vs {opp:6s}: {r['win']:.1%}")

    players = [("Random", lambda e: RandomPlayer(seed=0), "-"),
               ("Argmax", lambda e: ArgmaxSearchPlayer(e, seed=0), "-"),
               ("Greedy", lambda e: GreedyBayesianPlayer(e, seed=0), "-"),
               ("PPO", lambda e: PPOPlayer(e, old_pt), "PPO (5k boards)"),
               ("PPO", lambda e: PPOPlayer(e, new_pt), "PPO (200k boards, argmax)")]
    for opp in ("argmax", "greedy", "mixed", "random"):
        for name, make, model in players:
            add(model, name, make(test), test, "test (500, unseen)", opp)
    for opp in ("argmax", "mixed"):
        add("PPO (5k boards)", "PPO", PPOPlayer(old_train, old_pt), old_train, "training boards", opp)
        add("PPO (200k boards, argmax)", "PPO", PPOPlayer(new_train, new_pt), new_train,
            "training boards", opp)
    return rows


def fig_antiargmax_gap(rows):
    """Seen vs. unseen boards for the 5k-board and 200k-board models."""
    def get(model, opp, setups, key):
        return next(r[key] for r in rows if r["model"] == model and r["player"] == "PPO"
                    and r["opponents"] == opp and r["setups"].startswith(setups))
    groups = [("PPO (5k boards)", "argmax"), ("PPO (200k boards, argmax)", "argmax"),
              ("PPO (5k boards)", "mixed"), ("PPO (200k boards, argmax)", "mixed")]
    labels = ["5,000 boards\nvs. 3 argmax", "200k boards\nvs. 3 argmax",
              "5,000 boards\nvs. mixed", "200k boards\nvs. mixed"]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.9))
    bars(ax, labels, None,
         [[get(m, o, "training", "win") for m, o in groups], [get(m, o, "test", "win") for m, o in groups]],
         [[get(m, o, "training", "ci") for m, o in groups], [get(m, o, "test", "ci") for m, o in groups]],
         [BLUE, ORANGE], ["boards seen in training", "unseen boards"])
    ax.axvline(1.5, color=GRID, lw=1)
    ax.set_ylabel(f"Win rate\n({MIXED_GAMES} games per bar)")
    ax.set_title("4 players: a 40x larger board pool removes the train/test gap (95% CIs)", loc="left")
    ax.legend(loc="upper left", ncols=2)
    save(fig, "fig15_antiargmax_train_test_gap")


def fig_antiargmax_comparison(rows):
    opps = ["argmax", "greedy", "mixed", "random"]
    labels = ["vs. 3 argmax", "vs. 3 greedy", "vs. mixed\n(each seat 50% greedy)", "vs. 3 random"]
    series = [("-", "Random", "Random player", GRAY_LIGHT, None),
              ("-", "Greedy", "Greedy Bayesian", GRAY_DARK, None),
              ("-", "Argmax", "Argmax search", GRAY_DARK, "////"),
              ("PPO (5k boards)", "PPO", "PPO, 5k boards, no argmax opp.", BLUE, None),
              ("PPO (200k boards, argmax)", "PPO", "PPO, 200k boards, 60% argmax opp.", ORANGE, None)]

    def pick(model, player, opp, key):
        return next(r[key] for r in rows if r["model"] == model and r["player"] == player
                    and r["opponents"] == opp and r["setups"].startswith("test"))

    fig, ax = plt.subplots(figsize=(FULL_W, 3.2))
    x = np.arange(len(opps)); width = 0.16
    for k, (model, player, label, color, hatch) in enumerate(series):
        pos = x + (k - (len(series) - 1) / 2) * (width + 0.01)
        vals = [pick(model, player, o, "win") for o in opps]
        errs = [pick(model, player, o, "ci") for o in opps]
        ax.bar(pos, vals, width, label=label, linewidth=1, hatch=hatch,
               color="white" if hatch else color, edgecolor=color if hatch else "white")
        ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=2)
        for p_, v, e in zip(pos, vals, errs):
            ax.text(p_, v + e + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.set_xticks(x, labels); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.42); ax.set_yticks(np.linspace(0, 1, 6)); pct_fmt(ax)
    ax.set_ylabel(f"Win rate on 500 unseen 4p setups\n({MIXED_GAMES} games per bar)")
    ax.set_title("4 players: each player in the agent's seat on held-out setups (95% CIs)", loc="left")
    ax.legend(loc="upper left", ncols=2, fontsize=7)
    save(fig, "fig16_antiargmax_model_comparison")


def main_antiargmax():
    fig_antiargmax_learning_curve(load(AA_RUN))
    print("running 4p anti-argmax evaluations...")
    rows = run_antiargmax_evaluations()
    fig_antiargmax_gap(rows)
    fig_antiargmax_comparison(rows)
    write_tables(rows, stem="results_antiargmax", label="tab:results_antiargmax", games=MIXED_GAMES)


# ---- 4 players: opponent-aware beliefs ----------------------------------------
def _argmax_curve(log, n, window=5000):
    """Training win rate in games with exactly n argmax opponents."""
    keys = [k for k in log if k.startswith("win_by_opponents/") and k.endswith(f"_{n}_argmax")]
    merged = (np.concatenate([log[k][0] for k in keys]), np.concatenate([log[k][1] for k in keys]))
    return episode_curve({"m": merged}, "m", window)


def fig_aware_learning_curves(plain, aware):
    """Plain vs. aware beliefs, otherwise identical runs: training win rate by opponents."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.7), sharey=True)
    for ax, n, title in [(axes[0], 3, "3 argmax opponents"), (axes[1], 0, "No argmax opponents")]:
        for log, color, label in [(plain, BLUE, "plain beliefs"), (aware, ORANGE, "opponent-aware beliefs")]:
            s, v = _argmax_curve(log, n)
            ax.plot(s, v, color=color, label=label)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1); pct_fmt(ax); steps_fmt(ax)
        ax.set_xticks(np.arange(0, 2000001, 500000))
    axes[0].set_ylabel("Training win rate\n(rolling 5,000 games)")
    fig.suptitle("4 players: PPO training win rate with plain vs. opponent-aware belief input",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, fontsize=8)
    save(fig, "fig17_aware_learning_curves")


def run_aware_evaluations():
    test = Cryptid(4, setups_dir=SETUPS_ROOT / "setups_test_4p")
    pool = Cryptid(4, setups_dir=AA_POOL)
    plain_pt, aware_pt = AA_RUN / "agent.pt", AWARE_RUN / "agent.pt"
    players = [("Argmax", lambda e: ArgmaxSearchPlayer(e, seed=0), "-"),
               ("Aware argmax", lambda e: AwareArgmaxPlayer(e), "-"),
               ("PPO", lambda e: PPOPlayer(e, plain_pt), "PPO (plain beliefs)"),
               ("PPO", lambda e: PPOPlayer(e, aware_pt), "PPO (aware beliefs)")]
    rows, wins_by = [], {}
    for opp in ("argmax", "greedy", "mixed", "random"):
        for name, make, model in players:
            res = play(test, make(test), opp, MIXED_GAMES)
            r = _row(model, name, "test (500, unseen)", opp, *res)
            r["experiment"] = "aware"
            rows.append(r)
            wins_by[(name, model, opp)] = res[0] > 0
            print(f"  {model:20s} {name:13s} vs {opp:6s}: {r['win']:.1%}")
    for opp in ("argmax", "mixed"):
        r = _row("PPO (aware beliefs)", "PPO", "training boards", opp,
                 *play(pool, PPOPlayer(pool, aware_pt), opp, MIXED_GAMES))
        r["experiment"] = "aware"
        rows.append(r)
        print(f"  aware PPO on training boards vs {opp}: {r['win']:.1%}")
    # paired comparison (same games): aware PPO vs. the aware test bot
    paired = {}
    for opp in ("argmax", "greedy", "mixed", "random"):
        a = wins_by[("PPO", "PPO (aware beliefs)", opp)]
        b = wins_by[("Aware argmax", "-", opp)]
        only_ppo, only_bot = int((a & ~b).sum()), int((~a & b).sum())
        n = only_ppo + only_bot
        paired[opp] = (only_ppo, only_bot, (only_ppo - only_bot) / np.sqrt(n) if n else 0.0)
        print(f"  paired vs {opp:6s}: only aware PPO wins {only_ppo}, only aware bot wins {only_bot}, "
              f"z = {paired[opp][2]:+.2f}")
    return rows, paired


def fig_aware_comparison(rows):
    opps = ["argmax", "greedy", "mixed", "random"]
    labels = ["vs. 3 argmax", "vs. 3 greedy", "vs. mixed\n(each seat 50% greedy)", "vs. 3 random"]
    series = [("-", "Argmax", "Argmax search", GRAY_DARK, "////"),
              ("-", "Aware argmax", "Aware argmax (reads opponents' searches)", GRAY_DARK, None),
              ("PPO (plain beliefs)", "PPO", "PPO, plain beliefs", BLUE, None),
              ("PPO (aware beliefs)", "PPO", "PPO, opponent-aware beliefs", ORANGE, None)]

    def pick(model, player, opp, key):
        return next(r[key] for r in rows if r["model"] == model and r["player"] == player
                    and r["opponents"] == opp and r["setups"].startswith("test"))

    fig, ax = plt.subplots(figsize=(FULL_W, 3.2))
    x = np.arange(len(opps)); width = 0.2
    for k, (model, player, label, color, hatch) in enumerate(series):
        pos = x + (k - (len(series) - 1) / 2) * (width + 0.01)
        vals = [pick(model, player, o, "win") for o in opps]
        errs = [pick(model, player, o, "ci") for o in opps]
        ax.bar(pos, vals, width, label=label, linewidth=1, hatch=hatch,
               color="white" if hatch else color, edgecolor=color if hatch else "white")
        ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=2)
        for p_, v, e in zip(pos, vals, errs):
            ax.text(p_, v + e + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x, labels); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1.38); ax.set_yticks(np.linspace(0, 1, 6)); pct_fmt(ax)
    ax.set_ylabel(f"Win rate on 500 unseen 4p setups\n({MIXED_GAMES} games per bar)")
    ax.set_title("4 players: plain vs. opponent-aware beliefs, bots and PPO (95% CIs)", loc="left")
    ax.legend(loc="upper left", ncols=2, fontsize=7)
    save(fig, "fig18_aware_model_comparison")


def main_aware():
    assert AWARE_RUN is not None and (AWARE_RUN / "agent.pt").exists(), \
        "no finished Cryptid-4p-aware run (agent.pt) under RUNS_ROOT"
    print("aware run:", AWARE_RUN.name)
    fig_aware_learning_curves(load(AA_RUN), load(AWARE_RUN))
    print("running 4p aware-belief evaluations...")
    rows, paired = run_aware_evaluations()
    fig_aware_comparison(rows)
    for r in rows:                                     # paired test vs. the aware bot, PPO rows only
        hit = paired.get(r["opponents"]) if r["model"] == "PPO (aware beliefs)" and \
            r["setups"].startswith("test") else None
        r["only_ppo_vs_aware_bot"], r["only_aware_bot"], r["mcnemar_z"] = \
            (hit[0], hit[1], round(hit[2], 2)) if hit else ("", "", "")
    write_tables(rows, stem="results_aware", label="tab:results_aware", games=MIXED_GAMES)


def main():
    main_log, memo_log = load(MAIN_RUN), load(MEMO_RUN)
    fig_learning_curve(main_log)
    fig_episode_length(main_log)
    fig_diagnostics(main_log)
    fig_memorisation_curves(main_log, memo_log)
    print("running evaluations...")
    rows = run_evaluations()
    fig_baselines(rows)
    fig_generalisation(rows)
    write_tables(rows)
    fig_initial_belief()


if __name__ == "__main__":
    # python make_report_figures.py          -> everything
    # python make_report_figures.py mixed    -> only the mixed-opponent figures (8-10)
    # python make_report_figures.py negated  -> only the negated-clue figures (11-13)
    # python make_report_figures.py antiargmax -> only the 4p large-pool / argmax figures (14-16)
    if sys.argv[1:] == ["mixed"]:
        main_mixed()
    elif sys.argv[1:] == ["negated"]:
        main_negated()
    elif sys.argv[1:] == ["antiargmax"]:
        main_antiargmax()
    elif sys.argv[1:] == ["aware"]:                    # opponent-aware beliefs (figs 17-18)
        main_aware()
    else:
        main()
        main_mixed()
