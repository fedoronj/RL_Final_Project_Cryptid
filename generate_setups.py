"""
generate_setups.py - Make random Cryptid setups with exactly one solution.

Setup folders live in SETUPS_ROOT (C:\cryptid_data, outside OneDrive; see
Cryptid.py). Each setup has the same format as setups/setup01.json:
  - the six map tiles in a random order, each randomly flipped or not
  - one standing stone and one abandoned shack per structure colour
    (white, green, blue; plus black for 4-5 players), on distinct hexes
  - one different clue per player, chosen so that
      * exactly one hex satisfies every clue (unique solution), and
      * no clue is redundant (dropping any one clue leaves >1 hex),
    which is how the real game's puzzles are built.

Usage (from the project folder):
  python generate_setups.py                     # 10 setups for 3 players
  python generate_setups.py --n 50 --players 4 --seed 123
  python generate_setups.py --n 500 --seed 2 --test                 # -> setups_test
  python generate_setups.py --n 5000 --players 4 --seed 4           # -> setups_4p
  python generate_setups.py --n 500 --players 4 --seed 5 --test     # -> setups_test_4p

New files are numbered after the existing setupNN.json files, so nothing
is overwritten. A training run that is already going has read its setup
list at startup and is not affected by new files.
"""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

# --negated must take effect before Board is imported (it fixes the clue list)
if "--negated" in sys.argv:
    os.environ["CRYPTID_NEGATED"] = "1"

import numpy as np

from Board import Board, CLUES, BOARD_TILES, NEGATED
from HexGrid import HexGrid
from Cryptid import SETUPS_ROOT, setups_name

DATA_DIR = Path(__file__).parent / "data"
N_TILES = BOARD_TILES[0] * BOARD_TILES[1]
STRUCTURE_TYPES = ["standing_stone", "abandoned_shack"]


def structure_colors(n_players):
    # black structures are only used in 4-5 player games
    return ["white", "green", "blue"] + (["black"] if n_players >= 4 else [])


def random_layout(rng, grid, n_players):
    """Random tile order/flips and structure positions (no clues yet)."""
    order = rng.permutation(np.arange(1, N_TILES + 1))
    tiles = [[int(t), bool(rng.integers(2))] for t in order]

    colors = structure_colors(n_players)
    n_structures = len(colors) * len(STRUCTURE_TYPES)
    hexes = rng.choice(grid.n_hex, size=n_structures, replace=False)
    structures = []
    for k, (color, stype) in enumerate(itertools.product(colors, STRUCTURE_TYPES)):
        row, col = grid.rc(int(hexes[k]))
        structures.append({"row": int(row), "col": int(col),
                           "type": stype, "color": color})
    return {"tiles": tiles, "structures": structures}


def valid_clue_sets(board, n_players):
    """All sets of n_players distinct clues with one non-redundant solution."""
    ids = list(CLUES)
    masks = np.array([board.clue_masks[c] for c in ids])       # (n_clues, n_hex)
    # a clue true everywhere or nowhere can never be part of a valid puzzle
    useful = [i for i in range(len(ids)) if 0 < masks[i].sum() < board.grid.n_hex]

    found = []
    for combo in itertools.combinations(useful, n_players):
        if masks[list(combo)].all(axis=0).sum() != 1:
            continue
        # non-redundant: dropping any single clue must leave >1 candidate
        if all(masks[[c for c in combo if c != drop]].all(axis=0).sum() > 1
               for drop in combo):
            found.append([ids[i] for i in combo])
    return found


def signature(setup):
    """Key used to avoid writing the same setup twice."""
    return json.dumps({"tiles": setup["tiles"],
                       "structures": sorted(setup["structures"], key=json.dumps),
                       "clues": sorted(setup["clues"].values())}, sort_keys=True)


def load_signatures(folder):
    sigs = set()
    for p in sorted(Path(folder).glob("*.json")):
        try:
            sigs.add(signature(json.loads(p.read_text())))
        except (json.JSONDecodeError, KeyError):
            pass                                   # skip unreadable files
    return sigs


def generate(n, n_players, seed, out_dir, avoid_dirs=(), prefix="setup",
             max_tries_per_setup=200):
    rng = np.random.default_rng(seed)
    grid = HexGrid("odd-q")
    tiles = json.loads((DATA_DIR / "tiles.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(out_dir.glob("*.json"))
    seen = load_signatures(out_dir)
    for d in avoid_dirs:                           # e.g. keep test set disjoint from train
        seen |= load_signatures(d)
    numbers = [int(p.stem[len(prefix):]) for p in existing
               if p.stem.startswith(prefix) and p.stem[len(prefix):].isdigit()]
    next_num = max(numbers, default=0) + 1

    written = []
    for _ in range(n):
        for _attempt in range(max_tries_per_setup):
            setup = random_layout(rng, grid, n_players)
            board = Board.from_setup(grid, tiles, setup)
            options = valid_clue_sets(board, n_players)
            if not options:
                continue                           # no valid puzzle on this board
            clues = options[rng.integers(len(options))]
            clues = [clues[i] for i in rng.permutation(n_players)]
            setup["clues"] = {str(p): c for p, c in enumerate(clues)}

            sig = signature(setup)
            if sig in seen:
                continue
            seen.add(sig)

            # final check with the same code the game engine uses
            target = board.solve(clues)
            assert not board.is_redundant(clues)

            name = f"{prefix}{next_num:02d}"
            setup = {"_note": f"Generated ({n_players} players"
                              f"{', negated clues' if NEGATED else ''}), seed={seed}, "
                              f"solution at {grid.rc(target)}",
                     **setup}
            (out_dir / f"{name}.json").write_text(json.dumps(setup, indent=2))
            written.append((name, clues, grid.rc(target), len(options)))
            next_num += 1
            break
        else:
            raise RuntimeError(f"No valid setup found in {max_tries_per_setup} tries")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10, help="number of setups to make")
    ap.add_argument("--players", type=int, default=3, choices=[3, 4, 5])
    ap.add_argument("--seed", type=int, default=None,
                    help="random seed (omit for different setups each run)")
    ap.add_argument("--out", type=Path, default=None,
                    help="folder to write setups into (default SETUPS_ROOT/setups, "
                         "+ _neg with --negated, _test with --test, _4p/_5p for 4-5 players)")
    ap.add_argument("--test", action="store_true",
                    help="held-out test set: default folder *_test, prefix 'test', and "
                         "never repeat a setup from the matching training folder")
    ap.add_argument("--negated", action="store_true",
                    help="also use negated clues (48 clue types)")
    ap.add_argument("--avoid", type=Path, nargs="*", default=[],
                    help="folders whose setups must not be repeated "
                         "(use when making a test set)")
    ap.add_argument("--prefix", default="setup",
                    help="file name prefix, e.g. 'test' -> test01.json")
    args = ap.parse_args()
    if args.out is None:
        args.out = SETUPS_ROOT / setups_name(not args.test, args.players, args.negated)
    if args.test:
        train_dir = SETUPS_ROOT / setups_name(True, args.players, args.negated)
        args.avoid = list(args.avoid) + ([train_dir] if train_dir.is_dir() else [])
        if args.prefix == "setup":
            args.prefix = "test"

    for name, clues, target, n_options in generate(args.n, args.players,
                                                    args.seed, args.out,
                                                    args.avoid, args.prefix):
        print(f"{name}: solution {target}, clues {clues} "
              f"({n_options} valid clue sets on this board)")


if __name__ == "__main__":
    main()
