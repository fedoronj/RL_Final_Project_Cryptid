"""
turn1_check.py - Does the PPO agent search when it already knows the answer?

Plays the same games as evaluate.py (held-out setups, game g uses seed g,
random seat) and, at every decision the agent makes, records:
  - max_p      : highest Bayesian posterior over hexes (compute_beliefs)
  - top_legal  : whether searching that hex is legal
  - what the agent did (search / question, and which hex)
  - what GreedyBayesianPlayer would have done in the same state

Standalone: changes nothing used by training or evaluation.

Usage (from the project folder):
  python Training/turn1_check.py
  python Training/turn1_check.py --games 1000 --opponent greedy
  python Training/turn1_check.py --model C:/cryptid_data/runs/<run>/agent.pt --csv out.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if "--negated" in sys.argv:
    import os
    os.environ["CRYPTID_NEGATED"] = "1"

from Belief import compute_beliefs, greedy_choice                       # noqa: E402
from Cryptid import Cryptid, RUNS_ROOT, test_setups_dir                 # noqa: E402
from CryptidEnv import CryptidEnv                                       # noqa: E402
from Player import GreedyBayesianPlayer, PPOPlayer                      # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import make_opponent                                      # noqa: E402

DEFAULT_MODEL = RUNS_ROOT / "Cryptid-3p-mixed__ppo__1__1795991910" / "agent.pt"
BINS = [(0.0, 0.5, "p < 0.5"), (0.5, 0.9, "0.5 <= p < 0.9"),
        (0.9, 0.999, "0.9 <= p < 1"), (0.999, 1.01, "p = 1 (certain)")]


def run(engine, player, opponent, games):
    env = CryptidEnv(engine, opponent_factory=make_opponent(opponent), use_beliefs=False)
    action_ids = {a: i for i, a in enumerate(engine.actions)}
    rows = []
    for g in range(games):
        _, info = env.reset(seed=g)
        done, move, r = False, 0, 0.0
        game_rows = []
        while not done:
            obs = engine.observation(env.state, env.agent_seat)
            mask = info["action_mask"]
            b = compute_beliefs(obs["board_obj"], obs["tokens_raw"],
                                obs["own_clue_id"], obs["seat"])
            tp = b["target_probs"]
            top = int(np.argmax(tp))
            gch, _ = greedy_choice(obs["board_obj"], obs["tokens_raw"], obs["own_clue_id"],
                                   obs["seat"], mask, action_ids)
            a = player.choose_action(obs, mask)
            kind = engine.actions[a][0]
            hex_ = engine.actions[a][-1]
            game_rows.append(dict(
                game=g, move=move, turn=env.state.turn, max_p=float(tp.max()),
                top_legal=bool(mask[action_ids[("search", top)]]),
                kind=kind, hex=hex_, searched_top=(kind == "search" and hex_ == top),
                greedy_kind=gch[0] if gch else None))
            _, r, term, trunc, info = env.step(a)
            done = term or trunc
            move += 1
        for row in game_rows:
            row["won"] = r > 0
            row["n_moves"] = move
        rows += game_rows
    return rows


def report(name, rows):
    first = [x for x in rows if x["move"] == 0]
    n = len(first)
    print(f"\n=== {name}: {n} games, win {np.mean([x['won'] for x in first]):.1%} ===")
    print("First move, by the agent's own Bayesian confidence max_p:")
    print(f"  {'bucket':18s} {'games':>6s} {'share':>6s} {'searched top':>13s} "
          f"{'searched other':>15s} {'asked':>6s} {'greedy searches':>16s} {'win':>6s}")
    for lo, hi, label in BINS:
        b = [x for x in first if lo <= x["max_p"] < hi]
        if not b:
            continue
        st = np.mean([x["searched_top"] for x in b])
        so = np.mean([x["kind"] == "search" and not x["searched_top"] for x in b])
        q = np.mean([x["kind"] == "question" for x in b])
        gs = np.mean([x["greedy_kind"] == "search" for x in b])
        w = np.mean([x["won"] for x in b])
        print(f"  {label:18s} {len(b):6d} {len(b)/n:6.1%} {st:13.1%} {so:15.1%} "
              f"{q:6.1%} {gs:16.1%} {w:6.1%}")

    hi = [x for x in rows if x["max_p"] >= 0.9 and x["top_legal"]]
    if hi:
        print(f"All moves with max_p >= 0.9 (top hex searchable): {len(hi)}; "
              f"agent searched top hex {np.mean([x['searched_top'] for x in hi]):.1%}, "
              f"agrees with greedy {np.mean([(x['kind'] == x['greedy_kind']) for x in hi]):.1%}")
    allm = [x for x in rows if x["greedy_kind"]]
    print(f"All moves: agent's move type (search/question) matches greedy "
          f"{np.mean([x['kind'] == x['greedy_kind'] for x in allm]):.1%}")
    missed = [x for x in first if x["max_p"] >= 0.999 and not x["searched_top"]]
    if missed:
        print(f"Certain on move 1 but did not search the answer: {len(missed)} games "
              f"({len(missed)/n:.1%} of all); won {np.mean([x['won'] for x in missed]):.1%} of those")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--opponent", choices=["random", "greedy", "mixed"], default="greedy")
    ap.add_argument("--negated", action="store_true")
    ap.add_argument("--setups", type=Path, default=None)
    ap.add_argument("--csv", type=Path, default=None, help="save per-move rows here")
    args = ap.parse_args()
    if args.setups is None:
        args.setups = test_setups_dir(3)

    engine = Cryptid(3, setups_dir=args.setups)
    print(f"model: {args.model}\nsetups: {args.setups}\n"
          f"{args.games} games vs 2 {args.opponent} opponents")
    for name, player in [("ppo", PPOPlayer(engine, args.model, deterministic=True, seed=0)),
                         ("greedy", GreedyBayesianPlayer(engine, seed=0))]:
        rows = run(engine, player, args.opponent, args.games)
        report(name, rows)
        if args.csv and name == "ppo":
            with open(args.csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
