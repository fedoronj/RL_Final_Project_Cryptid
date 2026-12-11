import numpy as np

"""
hexgrid.py - Hex grid utilities for a 12 x 9 (108-hex) Cryptid board.

Hexes are stored with offset coordinates (row, col) and a flat index
idx = row * N_COLS + col (0..107). Distances and neighbors are computed
by converting to cube coordinates (q, r, s with q + r + s = 0).

Set LAYOUT to match the physical board:
  "odd-q"  : flat-topped hexes, odd columns shifted down
"""

import numpy as np

N_ROWS, N_COLS = 9, 12
N_HEX = N_ROWS * N_COLS

CUBE_DIRECTIONS = [(1, -1, 0), (1, 0, -1), (0, 1, -1),
                   (-1, 1, 0), (-1, 0, 1), (0, -1, 1)]


class HexGrid:
    def __init__(self, layout="odd-q", n_rows=N_ROWS, n_cols=N_COLS):
        if layout not in ("odd-q", "even-q", "odd-r", "even-r"):
            raise ValueError(f"Unknown layout: {layout}")
        self.layout = layout
        self.n_rows, self.n_cols = n_rows, n_cols
        self.n_hex = n_rows * n_cols

        # Cube coordinates for every hex, shape (n_hex, 3)
        self.cube = np.array([self.offset_to_cube(*self.rc(i))
                              for i in range(self.n_hex)], dtype=np.int16)

        # Pairwise distance matrix, shape (n_hex, n_hex)
        diff = np.abs(self.cube[:, None, :] - self.cube[None, :, :])
        self.dist = (diff.sum(axis=2) // 2).astype(np.int8)

        # Neighbor lists (only in-bounds hexes)
        self.neighbors = [self._neighbors(i) for i in range(self.n_hex)]

    # ---- index <-> (row, col) -------------------------------------------
    def idx(self, row, col):
        return row * self.n_cols + col

    def rc(self, idx):
        return divmod(idx, self.n_cols)

    def in_bounds(self, row, col):
        return 0 <= row < self.n_rows and 0 <= col < self.n_cols

    # ---- offset <-> cube --------------------------------------------------
    def offset_to_cube(self, row, col):
        if self.layout == "odd-q":
            q, r = col, row - (col - (col & 1)) // 2
        elif self.layout == "even-q":
            q, r = col, row - (col + (col & 1)) // 2
        elif self.layout == "odd-r":
            q, r = col - (row - (row & 1)) // 2, row
        else:  # even-r
            q, r = col - (row + (row & 1)) // 2, row
        return q, r, -q - r

    def cube_to_offset(self, q, r, s=None):
        if self.layout == "odd-q":
            col, row = q, r + (q - (q & 1)) // 2
        elif self.layout == "even-q":
            col, row = q, r + (q + (q & 1)) // 2
        elif self.layout == "odd-r":
            col, row = q + (r - (r & 1)) // 2, r
        else:  # even-r
            col, row = q + (r + (r & 1)) // 2, r
        return row, col

    def _neighbors(self, idx):
        q, r, s = (int(v) for v in self.cube[idx])
        result = []
        for dq, dr, ds in CUBE_DIRECTIONS:
            row, col = self.cube_to_offset(q + dq, r + dr)
            if self.in_bounds(row, col):
                result.append(self.idx(row, col))
        return result

    # ---- clue helper ------------------------------------------------------
    def within(self, n, target_mask):
        """Boolean mask of hexes within n spaces of any hex in target_mask."""
        target_mask = np.asarray(target_mask, dtype=bool)
        if not target_mask.any():
            return np.zeros(self.n_hex, dtype=bool)
        return (self.dist[:, target_mask] <= n).any(axis=1)

    # ---- text rendering ---------------------------------------------------
    def render(self, labels):
        """Print the board. labels: sequence of n_hex short strings (<= 3 chars)."""
        cell = lambda i: f"{labels[i]:^3}"
        lines = []
        if self.layout in ("odd-r", "even-r"):
            for row in range(self.n_rows):
                shifted = (row % 2 == 1) == (self.layout == "odd-r")
                indent = "  " if shifted else ""
                lines.append(indent + " ".join(cell(self.idx(row, c))
                                               for c in range(self.n_cols)))
        else:
            # Flat-topped: draw each row as two text lines, upper-sitting
            # columns on the first line and shifted-down columns on the second.
            down_parity = 1 if self.layout == "odd-q" else 0
            for row in range(self.n_rows):
                for parity in (1 - down_parity, down_parity):
                    parts = []
                    for c in range(self.n_cols):
                        parts.append(cell(self.idx(row, c)) if c % 2 == parity
                                     else "   ")
                    lines.append(" ".join(parts))
        print("\n".join(lines))


if __name__ == "__main__":
    grid = HexGrid("odd-q")
    print(f"{grid.n_hex} hexes, max distance on board: {grid.dist.max()}")
    centre = grid.idx(1, 5)
    print("Neighbors of (1, 5):", [grid.rc(i) for i in grid.neighbors[centre]])

    # Show distances from the centre hex
    grid.render([str(d) for d in grid.dist[centre]])



        