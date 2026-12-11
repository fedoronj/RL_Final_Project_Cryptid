import numpy as np
from Belief import compute_beliefs, greedy_choice
# from Cryptid import offset_of
from Board import CLUES
from Board import Board
import matplotlib.pyplot as plt
import torch


class Player:
    def __init__(self, name="player"):
        self.name = name

    def choose_action(self, observation, legal_mask):
        raise NotImplementedError("Each player type must implement this")

    def answer_question(self, observation, asker, hex_idx, kind="question"):
        """Truthful answer from this player's own clue. Bots use this as is.
        kind: "question" or "search" (only HumanPlayer uses it, for the prompt)."""
        board = observation["board_obj"]
        return bool(board.clue_masks[observation["own_clue_id"]][hex_idx])

class RandomPlayer(Player):
    def __init__(self, seed=None, name="random"):
        super().__init__(name)
        self.rng = np.random.default_rng(seed)

    def choose_action(self, observation, legal_mask):
        legal_ids = np.flatnonzero(legal_mask)
        return int(self.rng.choice(legal_ids))

class GreedyBayesianPlayer(Player): 
    def __init__(self, engine, search_threshold=0.9, seed=None, name="greedy"):
        super().__init__(name)
        self.engine = engine
        self.action_ids = {a: i for i, a in enumerate(engine.actions)}
        self.search_threshold = search_threshold
        self.rng = np.random.default_rng(seed)
        
    def choose_action(self, observation, legal_mask):
        seat = observation["seat"]
        best, b = greedy_choice(observation["board_obj"], observation["tokens_raw"],
                        observation["own_clue_id"], observation["seat"],
                        legal_mask, self.action_ids)
        # no consistent worlds: fallback
        if best is None:                          
            return int(np.random.choice(np.flatnonzero(legal_mask)))

        if best[0] == "search":
            return self.action_ids[best]
        _, target_seat, hex_idx = best           
        offset = (target_seat - seat) % len(observation["tokens_raw"])
        return self.action_ids[("question", offset, hex_idx)]

class ArgmaxSearchPlayer(Player):
    """Always search the legal hex with the highest posterior; never asks.
    A strong, fast-guessing baseline (beats GreedyBayesianPlayer at 3 and 4 players)."""
    def __init__(self, engine, seed=None, name="argmax"):
        super().__init__(name)
        self.n_hex = engine.grid.n_hex

    def choose_action(self, observation, legal_mask):
        tp = compute_beliefs(observation["board_obj"], observation["tokens_raw"],
                             observation["own_clue_id"], observation["seat"])["target_probs"]
        # search actions are the last n_hex
        search_legal = legal_mask[-self.n_hex:]          
        if search_legal.any():
            scores = np.where(search_legal, tp, -1.0)
            return len(legal_mask) - self.n_hex + int(np.argmax(scores))
         # no legal search: any legal move
        return int(np.flatnonzero(legal_mask)[0])       

class AwareArgmaxPlayer(ArgmaxSearchPlayer):
    """ArgmaxSearchPlayer that also reads opponents' search choices: a world whose
    clues would not have made an opponent search where it did is down-weighted
    (Belief.aware_beliefs). Test bot: does *where* opponents search carry
    information beyond the discs and cubes?"""
    def __init__(self, engine, eps=0.05, seed=None, name="aware"):
        super().__init__(engine, seed=seed, name=name)
        self.eps = eps

    def choose_action(self, observation, legal_mask):
        from Belief import aware_beliefs
        tp = aware_beliefs(observation["board_obj"], observation["tokens_raw"],
                           observation["own_clue_id"], observation["seat"],
                           observation["history"], self.eps)["target_probs"]
        search_legal = legal_mask[-self.n_hex:]
        if search_legal.any():
            scores = np.where(search_legal, tp, -1.0)
            return len(legal_mask) - self.n_hex + int(np.argmax(scores))
        return int(np.flatnonzero(legal_mask)[0])


class PPOPlayer(Player):
    def __init__(self, engine, model_path, use_beliefs=None, deterministic=True,
                 seed=None, name="PPO_player"):
        """
        model_path:    the agent.pt file saved at the end of Training/ppo.py
        use_beliefs:   must match the CryptidEnv setting used in training;
                       None = read it from the checkpoint (True for old ones)
        deterministic: True = always play the most likely legal action,
                       False = sample from the policy (more varied play)
        """
        super().__init__(name)
        from Agent import Agent
        self.engine = engine
        self.deterministic = deterministic
        self.generator = torch.Generator().manual_seed(seed) if seed is not None else None

        # load the weights onto the CPU; only the actor is used to pick moves
        ckpt = torch.load(model_path, map_location="cpu")
        self.use_beliefs = ckpt.get("use_beliefs", True) if use_beliefs is None else use_beliefs
        from Board import NEGATED
        trained_negated = ckpt.get("negated", False)
        if trained_negated != NEGATED:
            raise ValueError(f"{model_path} was trained with negated clues "
                             f"{'ON' if trained_negated else 'OFF'} but they are "
                             f"{'ON' if NEGATED else 'OFF'} now; "
                             f"{'add' if trained_negated else 'remove'} --negated.")
        self.obs_dim = ckpt["obs_dim"]
        # opponent-aware beliefs in the input (same size, so read the flag, not obs_dim)
        self.aware_beliefs = ckpt.get("aware_beliefs", False)
        # old checkpoints have no belief_alpha: build them without the bias
        has_bias = "belief_alpha" in ckpt["model_state_dict"]
        self.agent = Agent(ckpt["obs_dim"], ckpt["n_actions"], belief_bias=has_bias)
        self.agent.load_state_dict(ckpt["model_state_dict"])
        self.agent.eval()

    def choose_action(self, observation, legal_mask):
        from CryptidEnv import flatten_observation
        # 1. same flat vector the network saw during training
        x = flatten_observation(observation, self.use_beliefs, self.aware_beliefs)
        if x.shape[0] != self.obs_dim:
            raise ValueError(f"Observation has {x.shape[0]} values but the model "
                             f"expects {self.obs_dim}; check use_beliefs and n_players.")
        x = torch.as_tensor(x).unsqueeze(0)                       # (1, obs_dim)
        mask = torch.as_tensor(np.asarray(legal_mask, dtype=bool)).unsqueeze(0)

        # 2. actor logits, with illegal actions pushed to -inf
        with torch.no_grad():
            logits = self.agent.get_logits(x)
            logits = logits.masked_fill(~mask, float("-inf"))

        # 3. pick the best legal action, or sample one from the policy
        if self.deterministic:
            action = torch.argmax(logits, dim=1)
        else:
            probs = torch.softmax(logits, dim=1)
            action = torch.multinomial(probs, 1, generator=self.generator)
        return int(action.item())

class HumanPlayer(Player):
    def __init__(self, engine, setup, name="human"):
        super().__init__(name)
        self.engine = engine
        # self.setup_data = setup
        self.grid = engine.grid
        self.action_ids = {a: i for i, a in enumerate(engine.actions)}
        # create only one figure
        self.fig, self.ax = None, None
        self.clue_shown = False
        self.player_names = None    # optional names per seat for the board legend

    @staticmethod
    def clue_text(observation):
        return CLUES[observation["own_clue_id"]][0]

    def announce_clue(self, observation):
        """Print seat and clue the first time the game involves this player
        (a bot may ask a question before this player's first turn)."""
        if not self.clue_shown:
            print(f"\n*** You are player {observation['seat']}. "
                  f"Your clue: {self.clue_text(observation)} ***\n")
            self.clue_shown = True

    def show_board(self, observation, highlight=None, title=None):
        self.announce_clue(observation)
        if self.fig is None:                       # first turn: make the window once
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(11, 8))
        self.ax.clear()
        title = title or f"Player {observation['seat']}'s turn"
        n = len(observation["tokens_raw"])
        names = self.player_names or [""] * n
        labels = [f"Player {p}" + (" (you)" if p == observation["seat"]
                                   else f" ({names[p]})" if names[p] else "") for p in range(n)]
        observation["board_obj"].render(ax=self.ax, player_labels=labels,
                                        tokens=observation["tokens_raw"],
                                        highlight=highlight,
                                        title=f"{title}  |  your clue: {self.clue_text(observation)}")
        plt.pause(0.1)                             # let the window refresh

    def answer_question(self, observation, asker, hex_idx, kind="question"):
        row, col = self.grid.rc(hex_idx)
        if kind == "search":
            title = f"Player {asker} SEARCHES ({row}, {col}) - your answer"
            prompt = (f"Player {asker} is SEARCHING ({row}, {col}) (this is their whole turn). "
                      f"Could it be there?")
        else:
            title = f"Player {asker} asks player {observation['seat']} (you)"
            prompt = f"Player {asker} asks you: could it be at ({row}, {col})?"
        self.show_board(observation, highlight=[hex_idx], title=title)
        truth = super().answer_question(observation, asker, hex_idx)
        while True:
            reply = input(f"{prompt} (your clue: {self.clue_text(observation)}) [y/n]: ").strip().lower()
            if reply not in ("y", "n"):
                print("Type y or n."); continue
            if (reply == "y") != truth:
                print("Check your clue again: that's not what it says."); continue
            return truth

    def choose_action(self, observation, legal_mask):
        # render the board for the humanplayer: 
        # clear board of axes? How?

        # render
        self.show_board(observation)
        seat = observation["seat"]
        n_players = len(observation["tokens_raw"])
        # observation["board_obj"].render_text()     
        print(f"You are player {seat}. Your clue: "
              f"{CLUES[observation['own_clue_id']][0]}")

        while True:
            try:
                cmd = input("Command (q PLAYER ROW COL / s ROW COL): ").split()
                if cmd[0] == "q":
                    target, row, col = int(cmd[1]), int(cmd[2]), int(cmd[3])
                    if target == seat or not 0 <= target < n_players:
                        print("Pick another player's number."); continue
                    offset = (target - seat) % n_players
                    key = ("question", offset, self.grid.idx(row, col))
                elif cmd[0] == "s":
                    row, col = int(cmd[1]), int(cmd[2])
                    key = ("search", self.grid.idx(row, col))
                else:
                    print("Start with q or s."); continue

                if not self.grid.in_bounds(row, col):
                    print("That hex isn't on the board."); continue
                action = self.action_ids[key]
                if not legal_mask[action]:
                    print("That move isn't legal right now."); continue
                return action

            except (ValueError, IndexError):
                print("Couldn't read that. Example: q 2 3 4  or  s 3 4")

