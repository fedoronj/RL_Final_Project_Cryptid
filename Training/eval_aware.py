"""
eval_aware.py - Does reading *where* opponents search beat plain argmax?

Puts ArgmaxSearchPlayer and AwareArgmaxPlayer in the agent's seat for the same
games (game g uses seed g for everything), so the comparison is paired: we count
games only the aware bot wins and games only plain argmax wins (McNemar test).

  python Training/eval_aware.py --opponent argmax --games 1000 --eps 0.05
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from Cryptid import Cryptid, test_setups_dir                # noqa: E402
from evaluate import play                                   # noqa: E402
from Player import ArgmaxSearchPlayer, AwareArgmaxPlayer    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--opponent", default="argmax", choices=["random", "greedy", "argmax", "mixed"])
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.05])
    args = ap.parse_args()

    eng = Cryptid(args.players, setups_dir=test_setups_dir(args.players))
    t = time.time()
    base, _, _ = play(eng, ArgmaxSearchPlayer(eng), args.opponent, args.games)
    base_win = base > 0
    print(f"{args.players}p vs 3 {args.opponent}, {args.games} games on {eng.setups_dir.name}")
    print(f"  argmax          win {base_win.mean():6.1%}   ({time.time() - t:.0f}s)")
    for eps in args.eps:
        t = time.time()
        r, _, _ = play(eng, AwareArgmaxPlayer(eng, eps=eps), args.opponent, args.games)
        win = r > 0
        only_aware, only_base = int((win & ~base_win).sum()), int((~win & base_win).sum())
        n = only_aware + only_base
        # McNemar (normal approx.): are the discordant games split 50/50?
        z = (only_aware - only_base) / np.sqrt(n) if n else 0.0
        ci = 1.96 * np.sqrt(win.mean() * (1 - win.mean()) / len(win))
        print(f"  aware eps={eps:<5g} win {win.mean():6.1%} +/-{ci:4.1%}   "
              f"only aware wins {only_aware:4d}, only argmax wins {only_base:4d}, "
              f"z = {z:+.2f}   ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
