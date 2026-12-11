"""
state.py - Everything that changes during one game of Cryptid.

The Board is shared by reference (it never changes during a game), so
copying a GameState only copies the token array and a few integers.
"""

from dataclasses import dataclass, field

import numpy as np

NONE, DISC, CUBE = 0, 1, 2
PHASE_ACTION, PHASE_PENALTY_CUBE, PHASE_GAME_OVER = 0, 1, 2


@dataclass
class GameState:
    board: object                 # Board (static, shared)
    clues: list                   # clue ID per seat (hidden from others)
    target: int                   # hex index of the solution (hidden)
    tokens: np.ndarray            # (n_players, n_hex): NONE / DISC / CUBE
    current_player: int = 0
    phase: int = PHASE_ACTION
    turn: int = 0
    winner: int = -1
    history: list = field(default_factory=list)
    setup_name: str = ""
    seed: object = None

    @classmethod
    def initial(cls, board, clues, target, n_players, first_player=0):
        tokens = np.zeros((n_players, board.grid.n_hex), dtype=np.int8)
        return cls(board=board, clues=list(clues), target=target,
                   tokens=tokens, current_player=first_player)

    @property
    def n_players(self):
        return self.tokens.shape[0]

    def copy(self):
        return GameState(board=self.board, clues=list(self.clues),
                         target=self.target, tokens=self.tokens.copy(),
                         current_player=self.current_player, phase=self.phase,
                         turn=self.turn, winner=self.winner,
                         history=list(self.history),
                         setup_name=self.setup_name, seed=self.seed)

    def token_features(self, perspective):
        """Public token vectors, shape (2 * n_players, n_hex).

        Players are rotated so row 0/1 are always `perspective`'s own discs
        and cubes, then the next player in turn order, and so on. That way
        an agent sees the same layout whichever seat it plays from.
        """
        order = [(perspective + k) % self.n_players for k in range(self.n_players)]
        rows = []
        for p in order:
            rows.append((self.tokens[p] == DISC).astype(np.float32))
            rows.append((self.tokens[p] == CUBE).astype(np.float32))
        return np.stack(rows)