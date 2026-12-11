from gymnasium.utils.env_checker import check_env
from Cryptid import Cryptid
from CryptidEnv import CryptidEnv
from Player import RandomPlayer

game = Cryptid(n_players=3)
for i in range(100):
    env = CryptidEnv(game, lambda engine, seat, seed: RandomPlayer(seed=seed),
                    setup="setup01")
    check_env(env)

print("Environment passed the checker")