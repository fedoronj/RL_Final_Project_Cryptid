"""
evaluate.py - Measure how well a trained PPO agent plays on held-out setups.

Plays the same set of games with several players in the agent's seat:
  ppo     - the trained model (agent.pt)
  random  - RandomPlayer          (baseline: what "no skill" looks like)
  greedy  - GreedyBayesianPlayer  (baseline: a strong hand-written strategy)

Every player faces identical games: same setup, same seat, same first
player and same opponent seeds (game g always uses seed g), so differences
in win rate come from the player, not from luck of the draw.

Usage (from the project folder or Training/):
  python Training/evaluate.py                          # latest run, test setups
  python Training/evaluate.py --games 1000 --opponent greedy
  python Training/evaluate.py --model C:/cryptid_data/runs/<run>/agent.pt --setups C:/cryptid_data/setups
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# --negated must take effect before Board is imported (it fixes the clue list)
if "--negated" in sys.argv:
    import os
    os.environ["CRYPTID_NEGATED"] = "1"

from Cryptid import Cryptid, RUNS_ROOT, test_setups_dir        # noqa: E402
from CryptidEnv import CryptidEnv                              # noqa: E402
from Player import ArgmaxSearchPlayer, GreedyBayesianPlayer, PPOPlayer, RandomPlayer  # noqa: E402

RUNS_DIR = RUNS_ROOT


def latest_model():
    models = sorted(RUNS_DIR.glob("*/agent.pt"), key=lambda p: p.stat().st_mtime)
    if not models:
        raise FileNotFoundError(f"No agent.pt found under {RUNS_DIR}")
    return models[-1]


def make_opponent(kind, greedy_prob=0.5):
    if kind == "mixed":     # same per-seat draw as ppo.py's mixed_opponent_factory
        def factory(eng, seat, seed):
            if np.random.default_rng(seed).random() < greedy_prob:
                return GreedyBayesianPlayer(eng, seed=seed)
            return RandomPlayer(seed=seed)
        return factory
    if kind == "random":
        return lambda eng, seat, seed: RandomPlayer(seed=seed)
    if kind == "argmax":
        return lambda eng, seat, seed: ArgmaxSearchPlayer(eng, seed=seed)
    if kind == "greedy":
        return lambda eng, seat, seed: GreedyBayesianPlayer(eng, seed=seed)
    raise ValueError(kind)


def play(engine, player, opponent, games):
    """Play `games` games with `player` in the agent seat. Returns per-game stats."""
    # use_beliefs=False: the env's own flat observation is not used here
    # (PPOPlayer builds its input itself), so skip computing it.
    env = CryptidEnv(engine, opponent_factory=make_opponent(opponent),
                     use_beliefs=False)
    rewards, moves, turns = [], [], []
    for g in range(games):
        _, info = env.reset(seed=g)
        done, n, r = False, 0, 0.0
        while not done:
            obs = engine.observation(env.state, env.agent_seat)
            action = player.choose_action(obs, info["action_mask"])
            _, r, term, trunc, info = env.step(action)
            done = term or trunc
            n += 1
        rewards.append(r); moves.append(n); turns.append(env.state.turn)
    return np.array(rewards), np.array(moves), np.array(turns)


def summarize(name, rewards, moves, turns, seconds):
    n = len(rewards)
    win = (rewards > 0).mean()
    ci = 1.96 * np.sqrt(win * (1 - win) / n)           # 95% normal-approx interval
    return (f"{name:8s} win {win:6.1%} +/-{ci:5.1%}   loss {(rewards < 0).mean():6.1%}   "
            f"draw {(rewards == 0).mean():5.1%}   agent moves {moves.mean():5.1f}   "
            f"total turns {turns.mean():5.1f}   ({seconds:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, nargs="+", default=None,
                    help="one or more agent.pt files (default: newest under RUNS_ROOT)")
    ap.add_argument("--setups", type=Path, default=None,
                    help="folder of setups to play on (default: held-out test set, "
                         "SETUPS_ROOT/setups_test, _neg_test with --negated, _4p/_5p suffix)")
    ap.add_argument("--negated", action="store_true",
                    help="negated clues on (model must have been trained with --negated)")
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--players", type=int, default=3)
    ap.add_argument("--opponent", choices=["random", "greedy", "argmax", "mixed"], default="random",
                    help="mixed = each opponent seat greedy with probability 0.5")
    ap.add_argument("--compare", nargs="*", default=["random", "greedy"],
                    choices=["random", "greedy"],
                    help="baseline players to run in the agent's seat for comparison")
    ap.add_argument("--sample", action="store_true",
                    help="sample PPO actions instead of taking the most likely one")
    args = ap.parse_args()
    if args.setups is None:
        args.setups = test_setups_dir(args.players)

    models = args.model or [latest_model()]
    engine = Cryptid(args.players, setups_dir=args.setups)
    for i, m in enumerate(models):
        print(f"model{i if len(models) > 1 else ''}:    {m}")
    print(f"setups:    {args.setups} ({len(engine.setup_files)} files)")
    print(f"games:     {args.games} vs {args.players - 1} {args.opponent} opponents, "
          f"random seat each game\n")

    contenders = [(f"ppo{i}" if len(models) > 1 else "ppo",
                   PPOPlayer(engine, m, deterministic=not args.sample, seed=0))
                  for i, m in enumerate(models)]
    for b in args.compare:
        if b == "random":
            contenders.append(("random", RandomPlayer(seed=0)))
        else:
            contenders.append(("greedy", GreedyBayesianPlayer(engine, seed=0)))

    for name, player in contenders:
        t0 = time.time()
        stats = play(engine, player, args.opponent, args.games)
        print(summarize(name, *stats, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
