import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim, n_actions, n_hex=108, belief_bias=True, alpha_init=5.0):
        super().__init__()
        # belief bias: search_score[h] += alpha * belief[h]
        self.n_hex = n_hex
        self.belief_bias = belief_bias
        if belief_bias:
            self.belief_alpha = nn.Parameter(torch.tensor(alpha_init))
        # layer size increased to 256 from 64 in original PPO.py
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, n_actions), std=0.01),
        )

    def get_value(self, x):
        # get critic value
        return self.critic(x)

    def get_logits(self, x):
        # one score per action: [questions..., searches (last n_hex)]
        logits = self.actor(x)
        if self.belief_bias:
            # target_probs: last n_hex obs values
            belief = x[:, -self.n_hex:]          
            n = self.n_hex
            logits = torch.cat([logits[:, :-n],
                                logits[:, -n:] + self.belief_alpha * belief], dim=1)
        return logits

    def get_action_and_value(self, x, mask, action=None):
        # compute the score for every action (belief bias included)
        logits = self.get_logits(x)
        # illegal actions set to really small value
        logits = torch.where(mask, logits, torch.full_like(logits, -1e8))
        # softmax the logits: convert to probability dist. 
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)
