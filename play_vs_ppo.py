"""
play_vs_ppo.py - Play a game of Cryptid yourself against trained PPO bots.

Standalone script: it only loads a saved agent.pt and changes nothing used
by training, so you can train again afterwards without undoing anything.

Examples (run from the project folder):
  python play_vs_ppo.py                                # 3 players: you + 2 PPO bots
  python play_vs_ppo.py 4 --opponents greedy greedy ppo   # 4 players (needs 4-player setups/model)
  python play_vs_ppo.py --negated                      # newest negated model, 2 PPO opponents
  python play_vs_ppo.py --negated --opponents ppo greedy
  python play_vs_ppo.py --negated --seat 0 --seed 7
  python play_vs_ppo.py --model C:/cryptid_data/runs/Cryptid-3p-mixed__ppo__1__1795991910/agent.pt

Commands during the game:  q PLAYER ROW COL  (ask a player)   s ROW COL  (search)
"""

import argparse
import os
import sys
from pathlib import Path

# --negated must take effect before Board is imported (it fixes the clue list);
# the env var only lives in this process, so training is unaffected
if "--negated" in sys.argv:
    os.environ["CRYPTID_NEGATED"] = "1"

import numpy as np                                              # noqa: E402
import torch                                                    # noqa: E402

from Cryptid import Cryptid, RUNS_ROOT, test_setups_dir         # noqa: E402
from Player import ArgmaxSearchPlayer, GreedyBayesianPlayer, HumanPlayer, PPOPlayer, RandomPlayer  # noqa: E402

ROOT = Path(__file__).resolve().parent
RUNS = RUNS_ROOT


def newest_model(negated, n_actions):
    """Newest agent.pt whose 'negated' flag and action count match this game
    (the action count is n_players * 108, so it identifies the player count)."""
    for p in sorted(RUNS.glob("*/agent.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        if ckpt.get("negated", False) == negated and ckpt["n_actions"] == n_actions:
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("players", type=int, nargs="?", default=3, choices=[3, 4, 5],
                    help="number of players including you (default 3)")
    ap.add_argument("--negated", action="store_true", help="negated clues on (needs a negated model)")
    ap.add_argument("--model", type=Path, default=None, help="agent.pt (default: newest matching one)")
    ap.add_argument("--opponents", nargs="+", default=None,
                    choices=["ppo", "greedy", "argmax", "random"],
                    help="one per other seat, players-1 in total (default: all ppo)")
    ap.add_argument("--seat", type=int, default=None, choices=[0, 1, 2, 3, 4],
                    help="your seat, 0 to players-1 (default: random)")
    ap.add_argument("--seed", type=int, default=None, help="game seed (default: random)")
    ap.add_argument("--setup", default=None,
                    help="setup name, e.g. test07 (default: random held-out test setup)")
    ap.add_argument("--sample", action="store_true",
                    help="PPO samples from its policy instead of always playing its top move")
    args = ap.parse_args()
    n = args.players
    opponents = args.opponents or ["ppo"] * (n - 1)
    if len(opponents) != n - 1:
        ap.error(f"--opponents needs {n - 1} entries for {n} players, got {len(opponents)}")
    if args.seat is not None and args.seat >= n:
        ap.error(f"--seat must be 0 to {n - 1} for {n} players")

    negated = os.environ.get("CRYPTID_NEGATED") == "1"
    # 3 players: SETUPS_ROOT/setups_test; 4-5 players: setups_test_4p, setups_test_5p
    setups_dir = test_setups_dir(n)
    if not any(setups_dir.glob("*.json")):
        sys.exit(f"No setups in {setups_dir}. Make some with:\n  python generate_setups.py "
                 f"--n 500 --players {n}{' --negated' if negated else ''} --test")
    engine = Cryptid(n, setups_dir=setups_dir)

    model = None
    if "ppo" in opponents:
        model = args.model or newest_model(negated, len(engine.actions))
        if model is None:
            sys.exit(f"No {'negated ' if negated else ''}PPO model trained for {n} players under "
                     f"{RUNS}.\nTrain one, or use non-PPO opponents, e.g. "
                     f"--opponents {' '.join(['greedy'] * (n - 1))}")
        if torch.load(model, map_location="cpu", weights_only=False)["n_actions"] != len(engine.actions):
            sys.exit(f"{model} was not trained for {n} players.")
    rng = np.random.default_rng(args.seed)
    seed = args.seed if args.seed is not None else int(rng.integers(1 << 31))
    seat = args.seat if args.seat is not None else int(rng.integers(n))

    def make(kind, i):
        if kind == "ppo":
            return PPOPlayer(engine, model, deterministic=not args.sample, seed=seed + i,
                             name=f"PPO_{i}")
        if kind == "argmax":
            return ArgmaxSearchPlayer(engine)
        if kind == "greedy":
            return GreedyBayesianPlayer(engine, seed=seed + i)
        return RandomPlayer(seed=seed + i)

    others = iter(opponents)
    players = [HumanPlayer(engine, None) if i == seat else make(next(others), i) for i in range(n)]
    players[seat].player_names = [p.name for p in players]     # labels for the board legend

    print(f"players: {n}   model: {model or '-'}")
    print(f"clues:   {'standard + negated' if negated else 'standard'}   seed: {seed}")
    print("seats:   " + ", ".join(f"{i}={'YOU' if i == seat else p.name}" for i, p in enumerate(players)))
    print("commands: q PLAYER ROW COL (ask)   s ROW COL (search)\n")

    winner, turns, final = engine.play_game(players, setup=args.setup, seed=seed)

    print()
    if winner == seat:
        print(f"You win after {turns} turns!")
    elif winner == -1:
        print(f"Draw after {turns} turns.")
    else:
        print(f"Player {winner} ({players[winner].name}) wins after {turns} turns.")
    print("Cryptid was at", engine.grid.rc(final.target), "| setup:", final.setup_name)
    for i, c in enumerate(final.clues):
        print(f"  player {i} clue: {c}")
    input("Press Enter to close.")


if __name__ == "__main__":
    main()
