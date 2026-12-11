from Cryptid import Cryptid
from Player import RandomPlayer
from Player import HumanPlayer
from Player import GreedyBayesianPlayer
from Board import Board
import matplotlib.pyplot as plt
import json


game = Cryptid(n_players=3)
setup_data = json.loads((game.setups_dir / "setup02.json").read_text())

players = [GreedyBayesianPlayer(game), HumanPlayer(game, setup_data), GreedyBayesianPlayer(game)]

board = Board.from_setup(game.grid, game.tiles, setup_data)
board.render(show_coords=True, title="setup01")
plt.show()
winner, turns, final = game.play_game(players, "setup02", seed=42)

print(f"Winner: player {winner} after {turns} turns")
print("Target:", game.grid.rc(final.target), "| Clues:", final.clues)