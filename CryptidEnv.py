"""
CryptidEnv.py - Gymnasium environment for Cryptid.

One learning agent plays against scripted opponents. Each step() applies
the agent's action, then plays the opponents' turns automatically until
it is the agent's turn again or the game ends.

  observation : flat float32 vector (board, tokens, own clue, optional beliefs)
  action      : integer ID into engine.actions
  reward      : +1 agent wins, -1 an opponent wins, 0 otherwise
  info        : {"action_mask": bool array of legal actions}

Match the import names below to your file names.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from State import PHASE_GAME_OVER


class CryptidEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, engine, opponent_factory, setup=None,
                 agent_seat=None, use_beliefs=True, aware_beliefs=False):
        """
        engine:           a Cryptid instance (built once, reused every game)
        opponent_factory: function(engine, seat, seed) -> Player, used to
                          create a fresh opponent for each seat every reset
        setup:            setup file name, or None to let the seed choose
        agent_seat:       fixed seat for the agent, or None for a random
                          seat every game (recommended)
        use_beliefs:      append the Bayesian target probabilities to the
                          observation
        aware_beliefs:    use the opponent-aware beliefs (Belief.aware_beliefs)
                          for those target probabilities
        """
        super().__init__()
        self.aware_beliefs = aware_beliefs
        self.engine = engine
        self.opponent_factory = opponent_factory
        self.setup = setup
        self.fixed_seat = agent_seat
        self.use_beliefs = use_beliefs
        self.n_players = engine.n_players
        n_hex = engine.grid.n_hex

        self.action_space = spaces.Discrete(len(engine.actions))

        # Work out the observation size from one real observation
        probe = engine.new_game(seed=0, setup=setup)
        obs_dim = self._flatten(engine.observation(probe, 0)).shape[0]
        self.observation_space = spaces.Box(0.0, 1.0, shape=(obs_dim,),
                                            dtype=np.float32)

        self.state = None
        self.agent_seat = None
        self.opponents = None
        self._mask = np.zeros(len(engine.actions), dtype=bool)

    # ---- Gymnasium API -------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)                    # seeds self.np_random

        # An opponent can win before the agent's first turn. reset() can't
        # return a finished episode, so start a fresh game in that case.
        for _ in range(100):
            game_seed = int(self.np_random.integers(2**31 - 1))
            self.state = self.engine.new_game(seed=game_seed, setup=self.setup)

            if self.fixed_seat is None:
                self.agent_seat = int(self.np_random.integers(self.n_players))
            else:
                self.agent_seat = self.fixed_seat

            self.opponents = {
                seat: self.opponent_factory(self.engine, seat,
                                            int(self.np_random.integers(2**31 - 1)))
                for seat in range(self.n_players) if seat != self.agent_seat
            }

            self._play_opponents()
            if not self._over():
                break
        else:
            raise RuntimeError("Opponents finished 100 games in a row before "
                               "the agent could move; check the opponents.")
        return self._agent_obs(), self._info()

    def step(self, action):
        action = int(action)
        if not self._mask[action]:
            raise ValueError(f"Illegal action {action}: "
                             f"{self.engine.actions[action]}")

        self.state = self.engine.apply_action(self.state, action)
        if not self._over():
            self._play_opponents()

        terminated = self._over() and self.state.winner != -1
        truncated = self._over() and self.state.winner == -1   # turn limit
        if self.state.winner == self.agent_seat:
            reward = 1.0
        elif self.state.winner != -1:
            reward = -1.0
        else:
            reward = 0.0
        return self._agent_obs(), reward, terminated, truncated, self._info()

    def action_masks(self):
        """For libraries that ask for the mask directly (e.g. MaskablePPO)."""
        return self._mask.copy()

    # ---- helpers ---------------------------------------------------------------
    def _over(self):
        return self.state.phase == PHASE_GAME_OVER

    def _play_opponents(self):
        """Let opponents move until it's the agent's turn or the game ends."""
        while not self._over() and self.state.current_player != self.agent_seat:
            p = self.state.current_player
            obs = self.engine.observation(self.state, p)
            mask = self.engine.legal_actions(self.state)
            action = self.opponents[p].choose_action(obs, mask)
            self.state = self.engine.apply_action(self.state, action)

    def _agent_obs(self):
        obs = self.engine.observation(self.state, self.agent_seat)
        if self._over():
            self._mask = np.zeros(len(self.engine.actions), dtype=bool)
        else:
            self._mask = self.engine.legal_actions(self.state)
        return self._flatten(obs)

    def _info(self):
        return {"action_mask": self._mask.copy(),
                "agent_seat": self.agent_seat,
                "turn": self.state.turn,
                # how many opponents this game are GreedyBayesianPlayers (for logging)
                "n_greedy": sum(p.name == "greedy" for p in self.opponents.values()),
                "n_argmax": sum(p.name == "argmax" for p in self.opponents.values())}

    def _flatten(self, obs):
        return flatten_observation(obs, self.use_beliefs, self.aware_beliefs)


def flatten_observation(obs, use_beliefs=True, aware_beliefs=False):
    """Turn an engine observation dict into the flat vector the network sees.
    Shared by CryptidEnv and PPOPlayer so training and play use the same input.
    aware_beliefs: the last n_hex values are Belief.aware_beliefs (worlds weighted by
    how well they explain where opponents searched) instead of compute_beliefs.
    Same length either way."""
    parts = [obs["board"].ravel(),           # (13 * 108,)
             obs["tokens"].ravel(),          # (2 * n_players * 108,), own first
             obs["own_clue_mask"].ravel(),   # (108,)
             obs["own_clue"].ravel()]        # (n_clues,)
    if use_beliefs and aware_beliefs:
        from Belief import aware_beliefs as aware
        b = aware(obs["board_obj"], obs["tokens_raw"], obs["own_clue_id"], obs["seat"],
                  obs["history"])
        parts.append(b["target_probs"])      # (108,)
    elif use_beliefs:
        from Belief import compute_beliefs   # match your file name
        b = compute_beliefs(obs["board_obj"], obs["tokens_raw"],
                            obs["own_clue_id"], obs["seat"])
        parts.append(b["target_probs"])      # (108,)
    return np.concatenate(parts).astype(np.float32)
