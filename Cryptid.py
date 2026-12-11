"""
cryptid.py - The rules engine.

The seed controls every random choice in a game (which setup is used if
none is named, who goes first, which seat gets which clue), so the same
seed always reproduces the same game.
"""

import json
import os
from pathlib import Path

import numpy as np

from Board import Board, CLUES, NEGATED
from HexGrid import HexGrid
# from Player import HumanPlayer
from State import GameState, NONE, CUBE, PHASE_ACTION, DISC, PHASE_GAME_OVER
from Player import HumanPlayer

MAX_TURNS = 300

DATA_DIR = Path(__file__).parent / "data"            # tiles.json lives here

# Setup folders (setups, setups_test, setups_4p, ...) live outside OneDrive.
# Override with the CRYPTID_SETUPS_ROOT env var; falls back to data/ if missing.
SETUPS_ROOT = Path(os.environ.get("CRYPTID_SETUPS_ROOT", r"C:\cryptid_data"))
if not SETUPS_ROOT.is_dir():
    SETUPS_ROOT = DATA_DIR

# Training runs (TensorBoard logs + agent.pt) also live outside OneDrive.
# Override with CRYPTID_RUNS_ROOT; falls back to Training/runs without C:\cryptid_data.
RUNS_ROOT = Path(os.environ.get(
    "CRYPTID_RUNS_ROOT",
    SETUPS_ROOT / "runs" if SETUPS_ROOT != DATA_DIR else Path(__file__).parent / "Training" / "runs"))


def setups_name(train, n_players=3, negated=None):
    """Folder name for a setup set: setups / setups_test / setups_neg_test,
    with _4p or _5p appended for 4-5 players (3 players has no suffix)."""
    negated = NEGATED if negated is None else negated
    name = "setups" + ("_neg" if negated else "") + ("" if train else "_test")
    return name + ("" if n_players == 3 else f"_{n_players}p")


def test_setups_dir(n_players=3, negated=None):
    """Held-out test setups for this player count and clue set."""
    return SETUPS_ROOT / setups_name(False, n_players, negated)


class Cryptid:
    def __init__(self, n_players, layout="odd-q", data_dir=DATA_DIR, setups_dir=None,
                 procedural=False):
        """setups_dir: folder of setup files, e.g. SETUPS_ROOT/setups_test to
        evaluate on held-out setups. Default: SETUPS_ROOT/setups (setups_neg
        with negated clues), plus _4p / _5p for 4-5 players.
        procedural: generate a brand-new random setup for every game (same
        generator as generate_setups.py) instead of reading setup files, so
        no board is ever seen twice. Adds ~50 ms per game."""
        self.grid = HexGrid(layout)                # built once, shared
        self.n_players = n_players
        self.procedural = procedural
        self.data_dir = Path(data_dir)
        self.tiles = json.loads((self.data_dir / "tiles.json").read_text())
        default_dir = setups_name(train=True, n_players=n_players)
        self.setups_dir = Path(setups_dir) if setups_dir else SETUPS_ROOT / default_dir
        self.setup_files = sorted(self.setups_dir.glob("*.json"))
        self.actions = self._build_action_list()   # fixed encoding
        self.clue_ids = list(CLUES)                # fixed clue ordering

    # ---- game creation ----------------------------------------------------
    def new_game(self, seed=None, setup=None, shuffle_seats=True):
        """Start a game.

        seed:  int controlling all randomness (None = random each time)
        setup: name of a setup file (e.g. "example_setup") or None to let
               the seed pick one of the files in self.setups_dir
        """
        rng = np.random.default_rng(seed)

        if setup is None and self.procedural:
            setup_data = self._random_setup(rng)
            path = Path(f"procedural_{seed}")
        elif setup is None:
            path = self.setup_files[rng.integers(len(self.setup_files))]
            setup_data = json.loads(path.read_text())
        else:
            path = self.setups_dir / f"{setup}.json"
            setup_data = json.loads(path.read_text())

        # raises if not unique
        board = Board.from_setup(self.grid, self.tiles, setup_data)
        clues = [setup_data["clues"][str(p)] for p in range(self.n_players)]
        unknown = [c for c in clues if c not in CLUES]
        if unknown:
            raise ValueError(f"{path.name} uses clues {unknown} that are not enabled. "
                             "Negated clues need --negated (or CRYPTID_NEGATED=1).")
        target = board.solve(clues)               

        # which seat gets which clue
        if shuffle_seats:                          
            clues = [clues[i] for i in rng.permutation(self.n_players)]
        first_player = int(rng.integers(self.n_players))

        state = GameState.initial(board, clues, target, self.n_players,
                                  first_player=first_player)
        state.setup_name = path.stem
        state.seed = seed
        return state

    def _random_setup(self, rng, max_tries=200):
        """A fresh setup with a unique, non-redundant solution (see generate_setups.py)."""
        from generate_setups import random_layout, valid_clue_sets   # avoids a circular import
        for _ in range(max_tries):
            setup = random_layout(rng, self.grid, self.n_players)
            options = valid_clue_sets(Board.from_setup(self.grid, self.tiles, setup),
                                      self.n_players)
            if options:
                clues = options[rng.integers(len(options))]
                setup["clues"] = {str(p): c for p, c in enumerate(clues)}
                return setup
        raise RuntimeError(f"No valid setup found in {max_tries} tries")

    # ---- actions ----------------------------------------------------------
    def _build_action_list(self):
        """Every possible action, as tuples. The list index is the action ID."""
        n_hex = self.grid.n_hex
        actions = []
        for offset in range(1, self.n_players):    # ask the player `offset` seats ahead
            for h in range(n_hex):
                actions.append(("question", offset, h))
        for h in range(n_hex):
            actions.append(("search", h))
        return actions

    # ---- observations -----------------------------------------------------
    def observation(self, state, player):
        """What `player` is allowed to see, as arrays. Never includes the
        target or other players' clues."""
        own_clue = state.clues[player]
        clue_onehot = np.zeros(len(self.clue_ids), dtype=np.float32)
        clue_onehot[self.clue_ids.index(own_clue)] = 1.0
        return {
            "board": state.board.features(),                  # (13, 108)
            "tokens": state.token_features(player),           # (2*n_players, 108)
            "own_clue_mask": state.board.clue_masks[own_clue]
                                 .astype(np.float32),         # (108,)
            "own_clue": clue_onehot,                          # (n_clues,)
            "phase": state.phase,
            # Public / own information used by the belief code:
            "board_obj": state.board,                         # the map
            "tokens_raw": state.tokens.copy(),                # absolute seat order
            "own_clue_id": own_clue,
            "seat": player,
            # every question/search so far, in order (public: all players see each move)
            "history": list(state.history),
        }

    def offset_of(self, state, target):
        return (target - state.current_player) % state.n_players

    def target_player(self, state, offset):
        return (state.current_player + offset) % state.n_players

    def announce(self, event):
        rc = self.grid.rc(event["hex"])
        if event["type"] == "question":
            ans = "yes" if event["answer"] else "no"
            print(f"Player {event['asker']} asked player {event['target']} about {rc}: {ans}")
        else:
            result = "found it!" if event["success"] else "failed"
            answers = ", ".join(f"player {p} {'yes' if ok else 'no'}"
                                for p, ok in event["responses"])
            print(f"Player {event['searcher']} searched {rc} ({answers}): {result}")
    
    # checks with the actions available are legal, returns a mask array, of what form?:
    def legal_actions(self, state):
        """Boolean mask over self.actions: True where the action is legal."""
        mask = np.zeros(len(self.actions), dtype=bool)
        if state.phase != PHASE_ACTION:
            return mask                                   # nothing legal

        blocks = []

        # Questions: one block of 108 per offset, in action-list order
        for offset in range(1, state.n_players):
            target = self.target_player(state, offset)
            # target hasn't answered here
            blocks.append(state.tokens[target] == NONE)   

        # Searches: hexes my clue allows that have no cube on them
        my_clue = state.clues[state.current_player]
        clue_mask = state.board.clue_masks[my_clue]
        no_cube = ~(state.tokens == CUBE).any(axis=0)
        blocks.append(clue_mask & no_cube)

        legal = np.concatenate(blocks)
        mask[:len(legal)] = legal    
        return mask

    def apply_action(self, state, action):
        """Return a new state with `action` (an integer ID) applied."""
        if not self.legal_actions(state)[action]:
            raise ValueError(f"Illegal action {action}: {self.actions[action]}")

        new = state.copy()
        me = new.current_player
        kind = self.actions[action][0]

        if kind == "question":
            _, offset, hex_idx = self.actions[action]
            target = self.target_player(new, offset)
            allows = new.board.clue_masks[new.clues[target]][hex_idx]
            new.tokens[target, hex_idx] = DISC if allows else CUBE
            new.history.append({"type": "question", "asker": me, "target": target,
                                "hex": hex_idx, "answer": bool(allows)})

        elif kind == "search":
            _, hex_idx = self.actions[action]
            new.tokens[me, hex_idx] = DISC              # searcher's own disc
            responses = []
            for offset in range(1, new.n_players):      # others, in turn order
                p = self.target_player(new, offset)
                allows = new.board.clue_masks[new.clues[p]][hex_idx]
                new.tokens[p, hex_idx] = DISC if allows else CUBE
                responses.append((p, bool(allows)))
                # first cube ends the search
                if not allows:
                    break                               
            success = all(ok for _, ok in responses)
            new.history.append({"type": "search", "searcher": me, "hex": hex_idx,
                                "responses": responses, "success": success})
            if success:
                new.winner = me
                new.phase = PHASE_GAME_OVER
                return new

        # End of turn: pass to the next player
        new.turn += 1
        new.current_player = (me + 1) % new.n_players
        # draw: winner stays -1
        if new.turn >= MAX_TURNS:
            new.phase = PHASE_GAME_OVER                 
        return new

    def play_game(self, players, setup=None, seed=None):
        state = self.new_game(seed=seed, setup=setup)
        has_human = any(isinstance(p, HumanPlayer) for p in players)

        while state.phase != PHASE_GAME_OVER:
            p = state.current_player
            action = players[p].choose_action(self.observation(state, p),
                                            self.legal_actions(state))
            decoded = self.actions[action]

            if decoded[0] == "question":
                _, offset, hex_idx = decoded
                target = self.target_player(state, offset)
                players[target].answer_question(self.observation(state, target), p, hex_idx)

            elif decoded[0] == "search":
                hex_idx = decoded[1]
                for offset in range(1, state.n_players):
                    r = self.target_player(state, offset)
                    if not players[r].answer_question(self.observation(state, r), p, hex_idx,
                                                      kind="search"):
                        break                          # first "no" ends the search

            state = self.apply_action(state, action)
            if has_human:
                self.announce(state.history[-1])

        return state.winner, state.turn, state
        

# if __name__ == "__main__":
#     game = Cryptid(n_players=3)
#     # s1 = game.new_game(seed=42)
#     # s2 = game.new_game(seed=42)
#     p1 = RandomPlayer(seed=s1)
#     p2 = RandomPlayer(seed=s1)
#     p3 = RandomPlayer(seed=s1)
#     players = [p1,p2,p3]
#     game.play_game(players, s1)