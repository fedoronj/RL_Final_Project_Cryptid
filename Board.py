"""
board.py - What is on the map for one game of Cryptid.

HexGrid answers "what shape is the board?" (geometry, distances).
Board answers "what is on the board this game?" (terrain, animals,
structures) and "which hexes satisfy each clue?".

Board data lives in JSON files, not in code:
  data/tiles.json   - the six map tiles (transcribed once, by hand)
  setups/*.json      - (in SETUPS_ROOT, see Cryptid.py) one file per game setup: tile order and flips,
                       structure positions, and each player's clue
"""

import json
import os
from pathlib import Path

import numpy as np

from HexGrid import HexGrid

# ---- Encodings ----------------------------------------------------------
TERRAINS = ["forest", "desert", "swamp", "mountain", "water"]
TERRAIN_CODE = {"F": 0, "D": 1, "S": 2, "M": 3, "W": 4}

ANIMALS = ["none", "bear", "cougar"]
ANIMAL_CODE = {".": 0, "B": 1, "C": 2}

STRUCTURES = ["none", "standing_stone", "abandoned_shack"]
COLORS = ["none", "white", "green", "blue", "black"]

TILE_ROWS, TILE_COLS = 3, 6          # each map tile is 3 rows x 6 columns
BOARD_TILES = (3, 2)                  # tiles arranged 3 down x 2 across


# ---- Clue definitions ----------------------------------------------------
# Each clue maps to (description, function(board) -> boolean mask of hexes).
# These constructors cover the base-game clue categories. Check the exact
# list against the rulebook and add/remove entries to match it.

def _on_terrains(a, b):
    return (f"on {a} or {b}",
            lambda bd: (bd.terrain == TERRAINS.index(a)) |
                       (bd.terrain == TERRAINS.index(b)))

def _within_terrain(n, t):
    return (f"within {n} of {t}",
            lambda bd: bd.grid.within(n, bd.terrain == TERRAINS.index(t)))

def _within_any_animal(n):
    return (f"within {n} of either animal territory",
            lambda bd: bd.grid.within(n, bd.animal > 0))

def _within_animal(n, a):
    return (f"within {n} of {a} territory",
            lambda bd: bd.grid.within(n, bd.animal == ANIMALS.index(a)))

def _within_structure(n, s):
    article = "an" if s[0] in "aeiou" else "a"
    return (f"within {n} of {article} {s.replace('_', ' ')}",
            lambda bd: bd.grid.within(n, bd.structure == STRUCTURES.index(s)))

def _within_color(n, c):
    return (f"within {n} of a {c} structure",
            lambda bd: bd.grid.within(n, bd.color == COLORS.index(c)))


# Negated clues ("not within 2 of a bear", ...) as in the advanced game.
# Switched on for the whole process by the environment variable
# CRYPTID_NEGATED=1; the scripts set it for you when given --negated.
# It must be set before Board is imported, because the clue list (and so the
# observation size and clue IDs) is fixed at import time.
NEGATED = os.environ.get("CRYPTID_NEGATED", "0") == "1"


def _negate(fn):
    return lambda bd: ~fn(bd)


def build_clue_registry(negated=NEGATED):
    clues = {}
    for i, a in enumerate(TERRAINS):
        for b in TERRAINS[i + 1:]:
            clues[f"on_{a}_or_{b}"] = _on_terrains(a, b)
    for t in TERRAINS:
        clues[f"within1_{t}"] = _within_terrain(1, t)
    clues["within1_animal"] = _within_any_animal(1)
    for s in STRUCTURES[1:]:
        clues[f"within2_{s}"] = _within_structure(2, s)
    for a in ANIMALS[1:]:
        clues[f"within2_{a}"] = _within_animal(2, a)
    for c in COLORS[1:]:
        clues[f"within3_{c}"] = _within_color(3, c)
    if negated:
        for cid, (desc, fn) in list(clues.items()):
            clues[f"not_{cid}"] = (f"NOT {desc}", _negate(fn))
    return clues


CLUES = build_clue_registry()


# ---- Board ------------------------------------------------------------------
class Board:
    def __init__(self, grid, terrain, animal, structure, color):
        self.grid = grid
        self.terrain = terrain        # (108,) int codes into TERRAINS
        self.animal = animal          # (108,) int codes into ANIMALS
        self.structure = structure    # (108,) int codes into STRUCTURES
        self.color = color            # (108,) int codes into COLORS
        self.clue_masks = {cid: fn(self) for cid, (_, fn) in CLUES.items()}

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_setup(cls, grid, tiles, setup):
        """tiles: dict from tiles.json. setup: dict from a setup file."""
        n_hex = grid.n_hex
        terrain = np.zeros(n_hex, dtype=np.int8)
        animal = np.zeros(n_hex, dtype=np.int8)
        structure = np.zeros(n_hex, dtype=np.int8)
        color = np.zeros(n_hex, dtype=np.int8)

        layout = setup["tiles"]   # list of [tile_id, flipped], row-major
        assert len(layout) == BOARD_TILES[0] * BOARD_TILES[1]
        for slot, (tile_id, flipped) in enumerate(layout):
            t_rows, t_cols = cls._tile_arrays(tiles[str(tile_id)], flipped)
            r0 = (slot // BOARD_TILES[1]) * TILE_ROWS
            c0 = (slot % BOARD_TILES[1]) * TILE_COLS
            for r in range(TILE_ROWS):
                for c in range(TILE_COLS):
                    i = grid.idx(r0 + r, c0 + c)
                    terrain[i] = TERRAIN_CODE[t_rows[r][c]]
                    animal[i] = ANIMAL_CODE[t_cols[r][c]]

        for s in setup.get("structures", []):
            i = grid.idx(s["row"], s["col"])
            structure[i] = STRUCTURES.index(s["type"])
            color[i] = COLORS.index(s["color"])

        return cls(grid, terrain, animal, structure, color)

    @staticmethod
    def _tile_arrays(tile, flipped):
        terr = [row.split() for row in tile["terrain"]]
        anim = [row.split() for row in tile["animal"]]
        if flipped:  # rotate the tile 180 degrees
            terr = [row[::-1] for row in terr[::-1]]
            anim = [row[::-1] for row in anim[::-1]]
        return terr, anim

    @classmethod
    def load(cls, grid, tiles_path, setup_path):
        tiles = json.loads(Path(tiles_path).read_text())
        setup = json.loads(Path(setup_path).read_text())
        return cls.from_setup(grid, tiles, setup), setup

    # -- vectors for agents (one - hot) ---------------------------------------------------
    def features(self):
        """One-hot static board features, shape (n_features, n_hex).

        Rows: 5 terrains, 2 animals, 2 structure types, 4 structure colors.
        Use features().T for shape (n_hex, n_features), or reshape to
        (n_features, n_rows, n_cols) for a convolutional network.
        """
        parts = [
            np.eye(len(TERRAINS), dtype=np.float32)[self.terrain].T,
            np.eye(len(ANIMALS), dtype=np.float32)[self.animal][:, 1:].T,
            np.eye(len(STRUCTURES), dtype=np.float32)[self.structure][:, 1:].T,
            np.eye(len(COLORS), dtype=np.float32)[self.color][:, 1:].T,
        ]
        return np.concatenate(parts, axis=0)

    @staticmethod
    def feature_names():
        return (TERRAINS + ANIMALS[1:] + STRUCTURES[1:] + COLORS[1:])

    # -- puzzles ----------------------------------------------------------------
    def candidates(self, clue_ids):
        """Indices of hexes satisfying every clue in clue_ids."""
        mask = np.ones(self.grid.n_hex, dtype=bool)
        for cid in clue_ids:
            mask &= self.clue_masks[cid]
        return np.flatnonzero(mask)

    def solve(self, clue_ids):
        """Return the unique target hex, or raise if the puzzle is invalid."""
        sols = self.candidates(clue_ids)
        if len(sols) != 1:
            raise ValueError(f"Puzzle has {len(sols)} solutions, expected 1: "
                             f"{[self.grid.rc(i) for i in sols]}")
        return int(sols[0])

    def is_redundant(self, clue_ids):
        """True if some clue could be dropped and the answer stays unique."""
        return any(len(self.candidates([c for c in clue_ids if c != drop])) == 1
                   for drop in clue_ids)

    # -- rendering --------------------------------------------------------------
    def labels(self):
        """Short text label per hex, e.g. 'Fb*' = forest, bear, structure."""
        out = []
        for i in range(self.grid.n_hex):
            t = "FDSMW"[self.terrain[i]]
            a = ".bc"[self.animal[i]]
            s = "*" if self.structure[i] else " "
            out.append(t + a + s)
        return out

    def render_text(self):
        self.grid.render(self.labels())

    def render(self, ax=None, tokens=None, probs=None, highlight=None,
               player_colors=None, show_coords=True, title=None, player_labels=None):
        """Draw the board with matplotlib.

        tokens:        optional (n_players, n_hex) array, 0 none, 1 disc, 2 cube
        probs:         optional (n_hex,) array to shade hexes (e.g. beliefs)
        highlight:     optional list of hex indices to outline (e.g. the target)
        player_labels: optional list of names per seat; with tokens, adds a
                       legend of player colours and disc/cube meaning
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, RegularPolygon, Rectangle

        terrain_colors = {0: "#3f7d3a", 1: "#e3c16f", 2: "#6b5b8c",
                          3: "#9a9a9a", 4: "#4a90c9"}
        structure_colors = {1: "white", 2: "#2e9e4f", 3: "#2c5fd1", 4: "black"}
        animal_edge = {1: "#111111", 2: "#d0302b"}
        # bright, saturated colours that don't match any terrain (forest green,
        # desert yellow, swamp purple, mountain grey, water blue)
        player_colors = player_colors or ["#ff2d2d", "#00e5ff", "#ff4fd8",
                                          "#a6ff00", "#ff8c00"]
        import matplotlib.patheffects as pe
        coord_style = dict(fontsize=8, fontweight="bold", color="white",
                           path_effects=[pe.withStroke(linewidth=2, foreground="black")])

        if ax is None:
            _, ax = plt.subplots(figsize=(11, 8))
        size = 1.0
        flat = self.grid.layout in ("odd-q", "even-q")
        orientation = np.pi / 6 if flat else 0.0

        for i in range(self.grid.n_hex):
            x, y = self.hex_center(i, size)
            face = terrain_colors[int(self.terrain[i])]
            ax.add_patch(RegularPolygon((x, y), 6, radius=size,
                                        orientation=orientation,
                                        facecolor=face, edgecolor="#222222",
                                        linewidth=0.8))
            if probs is not None and probs[i] > 0:
                ax.add_patch(RegularPolygon((x, y), 6, radius=size * 0.95,
                                            orientation=orientation,
                                            facecolor="yellow",
                                            alpha=float(min(1, probs[i]) * 0.8),
                                            edgecolor="none"))
            if self.animal[i]:
                ax.add_patch(RegularPolygon((x, y), 6, radius=size * 0.82,
                                            orientation=orientation, fill=False,
                                            edgecolor=animal_edge[int(self.animal[i])],
                                            linewidth=2.2, linestyle="--"))
            if self.structure[i]:
                sc = structure_colors[int(self.color[i])]
                if self.structure[i] == 1:   # standing stone: octagon
                    ax.add_patch(RegularPolygon((x, y + 0.35), 8, radius=0.25,
                                                facecolor=sc, edgecolor="black"))
                else:                         # abandoned shack: triangle
                    ax.add_patch(RegularPolygon((x, y + 0.35), 3, radius=0.3,
                                                facecolor=sc, edgecolor="black"))
            if tokens is not None:
                for p in range(tokens.shape[0]):
                    if tokens[p, i] == 0:
                        continue
                    # one slot per seat, centred along the bottom of the hex
                    tx = x + (p - (tokens.shape[0] - 1) / 2) * 0.36
                    ty = y - 0.5
                    pc = player_colors[p % len(player_colors)]
                    if tokens[p, i] == 1:
                        ax.add_patch(Circle((tx, ty), 0.16, facecolor=pc,
                                            edgecolor="black", linewidth=1.2, zorder=3))
                    else:
                        ax.add_patch(Rectangle((tx - 0.15, ty - 0.15), 0.3, 0.3,
                                               facecolor=pc, edgecolor="black",
                                               linewidth=1.2, zorder=3))
            if show_coords:
                r, c = self.grid.rc(i)
                ax.text(x, y - 0.05, f"{r},{c}", ha="center", va="center", **coord_style)

        for i in highlight or []:
            x, y = self.hex_center(i, size)
            ax.add_patch(RegularPolygon((x, y), 6, radius=size,
                                        orientation=orientation, fill=False,
                                        edgecolor="red", linewidth=3))

        if tokens is not None:
            from matplotlib.lines import Line2D
            labels = player_labels or [f"Player {p}" for p in range(tokens.shape[0])]
            handles = [Line2D([], [], marker="s", ls="none", markersize=12,
                              markerfacecolor=player_colors[p % len(player_colors)],
                              markeredgecolor="black", label=labels[p])
                       for p in range(tokens.shape[0])]
            handles += [Line2D([], [], ls="none", label=""),
                        Line2D([], [], marker="o", ls="none", markersize=8, markerfacecolor="white",
                               markeredgecolor="black", label="disc: could be here"),
                        Line2D([], [], marker="s", ls="none", markersize=8, markerfacecolor="white",
                               markeredgecolor="black", label="cube: not here")]
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0),
                      frameon=False, fontsize=9, title="Players", alignment="left")

        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.axis("off")
        if title:
            ax.set_title(title)
        return ax

    def hex_center(self, i, size=1.0):
        """Pixel centre of hex i; row 0 is drawn at the top."""
        row, col = self.grid.rc(i)
        s3 = np.sqrt(3)
        layout = self.grid.layout
        if layout == "odd-q":
            x, y = 1.5 * size * col, s3 * size * (row + 0.5 * (col & 1))
        elif layout == "even-q":
            x, y = 1.5 * size * col, s3 * size * (row + 0.5 * (1 - (col & 1)))
        elif layout == "odd-r":
            x, y = s3 * size * (col + 0.5 * (row & 1)), 1.5 * size * row
        else:  # even-r
            x, y = s3 * size * (col + 0.5 * (1 - (row & 1))), 1.5 * size * row
        return x, -y


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = HexGrid("odd-q")
    from Cryptid import SETUPS_ROOT
    board, setup = Board.load(grid, "data/tiles.json",
                              SETUPS_ROOT / "setups" / "setup01.json")
    board.render_text()

    clue_ids = list(setup["clues"].values())
    for p, cid in setup["clues"].items():
        print(f"Player {p}: {CLUES[cid][0]} "
              f"({board.clue_masks[cid].sum()} hexes)")
    sols = board.candidates(clue_ids)
    print("Candidate hexes:", [grid.rc(i) for i in sols])

    board.render(highlight=list(sols), title="Example setup (placeholder tiles)")
    plt.savefig("board_example.png", dpi=150, bbox_inches="tight")
    print("Saved board_example.png")