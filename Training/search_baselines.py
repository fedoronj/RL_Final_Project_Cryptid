"""
search_baselines.py - No-training baselines for the belief-bias PPO agent.

  argmax        - always search the most likely legal hex (never asks)
  greedy@t      - GreedyBayesianPlayer's rule with search threshold t
                  (search if top posterior >= t, else ask the best question)
  ppo           - a trained model, for side-by-side comparison

Same games as evaluate.py: held-out setups, game g uses seed g, random seat.

Usage (from the project folder):
  python Training/search_baselines.py
  python Training/search_baselines.py --opponent mixed --thresholds 0.9 0.5
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from Belief import greedy_choice                                      # noqa: E402
from Cryptid import Cryptid, RUNS_ROOT, test_setups_dir               # noqa: E402
from Player import ArgmaxSearchPlayer, Player, PPOPlayer              # noqa: E402
from evaluate import play, summarize                                  # noqa: E402

DEFAULT_MODEL = RUNS_ROOT / "Cryptid-3p-mixed-bias__ppo__1__1796229123" / "agent.pt"


class ThresholdGreedyPlayer(Player):
    """GreedyBayesianPlayer's rule, with the search threshold actually applied."""
    def __init__(self, engine, threshold, name=None):
        super().__init__(name or f"greedy@{threshold}")
        self.engine = engine
        self.threshold = threshold
        self.action_ids = {a: i for i, a in enumerate(engine.actions)}

    def choose_action(self, observation, legal_mask):
        best, _ = greedy_choice(observation["board_obj"], observation["tokens_raw"],
                                observation["own_clue_id"], observation["seat"],
                                legal_mask, self.action_ids, search_threshold=self.threshold)
        if best is None:
            return int(np.flatnonzero(legal_mask)[0])
        if best[0] == "search":
            return self.action_ids[best]
        _, target_seat, hex_idx = best
        offset = (target_seat - observation["seat"]) % len(observation["tokens_raw"])
        return self.action_ids[("question", offset, hex_idx)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--opponent", choices=["random", "greedy", "mixed"], default="greedy")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.9, 0.7, 0.5, 0.3])
    args = ap.parse_args()

    engine = Cryptid(3, setups_dir=test_setups_dir(3))
    print(f"{args.games} games vs 2 {args.opponent} opponents (held-out setups)\n")
    contenders = [("ppo", PPOPlayer(engine, args.model, deterministic=True, seed=0)),
                  ("argmax", ArgmaxSearchPlayer(engine))]
    contenders += [(f"g@{t}", ThresholdGreedyPlayer(engine, t)) for t in args.thresholds]
    for name, player in contenders:
        t0 = time.time()
        print(summarize(name, *play(engine, player, args.opponent, args.games),
                        time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
