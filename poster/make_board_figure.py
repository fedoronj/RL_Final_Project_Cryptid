"""Render the poster's board figure: a held-out 3-player setup after a few
random questions. Left: the board and the answer tokens. Right: player 0's
exact Bayesian posterior over the cryptid's hex (the belief fed to the agent).

Usage (from the project folder): python poster/make_board_figure.py [seed]
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import RegularPolygon
from matplotlib.colors import LinearSegmentedColormap
from Cryptid import Cryptid, test_setups_dir
from Player import RandomPlayer
from Belief import compute_beliefs
from Board import CLUES

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2
N_MOVES = 4
eng = Cryptid(3, setups_dir=test_setups_dir(3))
s = eng.new_game(seed=SEED)
players = [RandomPlayer(seed=SEED + p) for p in range(3)]
for _ in range(N_MOVES):
    p = s.current_player
    mask = eng.legal_actions(s)
    mask[-eng.grid.n_hex:] = False            # questions only, so the game goes on
    s = eng.apply_action(s, players[p].choose_action(eng.observation(s, p), mask))
o = eng.observation(s, 0)
b = compute_beliefs(o["board_obj"], o["tokens_raw"], o["own_clue_id"], 0)
tp = b["target_probs"]
print("clue:", CLUES[o["own_clue_id"]][0], "| worlds", len(b["worlds"]), "| max p", tp.max())

plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"wspace": 0.04})
s.board.render(ax=axl, tokens=s.tokens, show_coords=False,
               player_labels=["P0 (agent)", "P1", "P2"])
leg = axl.get_legend()
leg.remove()

# right: posterior heat map, one blue hue, light -> dark
cmap = LinearSegmentedColormap.from_list("b", ["#dcebfb", "#257de0", "#0b3a73"])
for i in range(eng.grid.n_hex):
    x, y = s.board.hex_center(i)
    face = "#efefef" if tp[i] == 0 else cmap(tp[i] / tp.max())
    axr.add_patch(RegularPolygon((x, y), 6, radius=1.0, orientation=np.pi / 6,
                                 facecolor=face, edgecolor="white", linewidth=1.2))
    if tp[i] > 0:
        axr.text(x, y, f"{tp[i]:.0%}", ha="center", va="center", fontsize=13,
                 color="white" if tp[i] / tp.max() > 0.45 else "#191919", weight="bold")
for ax in (axl, axr):
    ax.set_aspect("equal"); ax.autoscale_view(); ax.axis("off")
axl.set_title("Board + answer tokens", fontsize=17, color="#191919")
axr.set_title("Agent's posterior over the cryptid's hex", fontsize=17, color="#191919")
out = Path(__file__).parent / "fig_board_belief.pdf"
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.with_suffix(".png"), dpi=110, bbox_inches="tight")
