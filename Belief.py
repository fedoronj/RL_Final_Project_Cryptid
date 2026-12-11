"""
belief.py - Exact Bayesian beliefs for Cryptid.

Hidden information = each opponent's clue. Every token on the board is
certain evidence (disc: clue allows the hex, cube: clue forbids it), so
the posterior is uniform over clue assignments consistent with all tokens
and with the puzzle having exactly one solution.

These functions take only what a player may legitimately see: the board,
the public token array, their own clue ID and their seat. They never
receive the GameState, so they cannot read other clues or the target.
"""

import numpy as np

from Board import CLUES
from State import DISC, CUBE, NONE

CLUE_IDS = list(CLUES)


def clue_matrix(board):
    """(n_clues, n_hex) boolean matrix of clue masks, in CLUE_IDS order."""
    return np.stack([board.clue_masks[c] for c in CLUE_IDS])


def candidate_clues(M, tokens, player):
    """Clue indices consistent with every disc and cube of `player`."""
    discs = tokens[player] == DISC
    cubes = tokens[player] == CUBE
    ok = M[:, discs].all(axis=1) & ~M[:, cubes].any(axis=1)
    return np.flatnonzero(ok)


def compute_beliefs(board, tokens, own_clue_id, player, distinct_clues=True):
    """Beliefs from `player`'s point of view.

    board:       the Board (public)
    tokens:      (n_players, n_hex) token array in absolute seat order (public)
    own_clue_id: this player's clue ID string (their own private info)
    player:      this player's seat

    Returns dict with target_probs (n_hex,), clue_probs {opponent: (n_clues,)},
    worlds [(clue indices per opponent, target hex)], opponents, M, plus the
    same worlds as arrays: world_combos (n_worlds, n_opponents) and
    world_targets (n_worlds,).

    Vectorised: world masks are built one opponent at a time with NumPy,
    dropping combos whose intersection is already empty (it can only shrink)
    or that repeat a clue. Worlds come out in itertools.product order.
    """
    M = clue_matrix(board)
    n_hex = M.shape[1]
    n_players = tokens.shape[0]
    own = CLUE_IDS.index(own_clue_id)
    opponents = [p for p in range(n_players) if p != player]
    cands = [candidate_clues(M, tokens, p) for p in opponents]

    combos = np.zeros((1, 0), dtype=np.int64)     # clue indices chosen so far
    masks = M[own][None, :]                       # (n_combos, n_hex)
    for cand in cands:
        n = len(combos)
        new = np.repeat(masks, len(cand), axis=0) & np.tile(M[cand], (n, 1))
        combos = np.hstack([np.repeat(combos, len(cand), axis=0),
                            np.tile(cand, n)[:, None]])
        keep = new.any(axis=1)
        if distinct_clues:
            c = combos[:, -1]
            keep &= (c != own) & ~(combos[:, :-1] == c[:, None]).any(axis=1)
        combos, masks = combos[keep], new[keep]

    unique = masks.sum(axis=1) == 1               # valid puzzle: unique answer
    world_combos = combos[unique]
    world_targets = masks[unique].argmax(axis=1)
    worlds = list(zip(map(tuple, world_combos.tolist()), world_targets.tolist()))

    n_worlds = len(worlds)
    target_probs = np.bincount(world_targets, minlength=n_hex).astype(float)
    clue_probs = {p: np.bincount(world_combos[:, k], minlength=len(CLUE_IDS)).astype(float)
                  for k, p in enumerate(opponents)}
    if n_worlds:
        target_probs /= n_worlds
        for p in opponents:
            clue_probs[p] /= n_worlds

    return {"target_probs": target_probs, "clue_probs": clue_probs,
            "worlds": worlds, "opponents": opponents, "M": M,
            "world_combos": world_combos, "world_targets": world_targets}


def search_likelihoods(board, history, n_players, player, eps=0.05):
    """How well each opponent clue explains *where* that opponent searched.

    Tokens only record a search's answers (searcher's clue allows the hex, the
    responders' clues allow/forbid it). This adds the searcher's choice: a player
    who searches the most likely hex under its own posterior (ArgmaxSearchPlayer,
    and GreedyBayesianPlayer once it is confident) picks a hex that depends on its
    clue. For each opponent search we rebuild the tokens it saw (replaying the
    public history from an empty board) and, for each clue c it might hold, ask
    whether c makes the chosen hex its top legal search:
        P(search h | c) = (1 - eps) * [h is a top hex under c] / (#tied top hexes)
                          + eps / (#legal searches)
    eps covers players that search elsewhere (random players, other strategies).

    Returns {opponent seat: (n_clues,) likelihood}, 1 for clues never tested.
    """
    M = clue_matrix(board)
    tokens = np.zeros((n_players, M.shape[1]), dtype=np.int8)
    lik = {p: np.ones(len(CLUE_IDS)) for p in range(n_players) if p != player}
    for ev in history:
        if ev["type"] == "search" and ev["searcher"] != player:
            p, h = ev["searcher"], ev["hex"]
            no_cube = ~(tokens == CUBE).any(axis=0)
            # only clues still possible for p need testing (tokens before this search)
            for c in candidate_clues(M, tokens, p):
                if not M[c, h]:
                    continue                    # p's own disc rules c out anyway
                legal = M[c] & no_cube          # p's legal searches if its clue were c
                tp = compute_beliefs(board, tokens, CLUE_IDS[c], p)["target_probs"]
                scores = np.where(legal, tp, -1.0)
                top = scores >= scores.max() - 1e-12
                lik[p][c] *= (1 - eps) * top[h] / top.sum() + eps / legal.sum()
        # apply the event's tokens, exactly as Cryptid.apply_action does
        if ev["type"] == "question":
            tokens[ev["target"], ev["hex"]] = DISC if ev["answer"] else CUBE
        else:
            tokens[ev["searcher"], ev["hex"]] = DISC
            for q, ok in ev["responses"]:
                tokens[q, ev["hex"]] = DISC if ok else CUBE
    return lik


def aware_beliefs(board, tokens, own_clue_id, player, history, eps=0.05):
    """compute_beliefs, with each world weighted by how well its opponent clues
    explain where those opponents chose to search (search_likelihoods)."""
    b = compute_beliefs(board, tokens, own_clue_id, player)
    lik = search_likelihoods(board, history, tokens.shape[0], player, eps)
    w = np.ones(len(b["world_targets"]))
    for k, p in enumerate(b["opponents"]):
        w *= lik[p][b["world_combos"][:, k]]
    if w.sum() > 0:
        b["target_probs"] = np.bincount(b["world_targets"], weights=w,
                                        minlength=board.grid.n_hex) / w.sum()
    b["world_weights"] = w
    return b


def entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return max(0.0, float(-(p * np.log2(p)).sum()))


def _row_entropy(counts):
    """entropy() of each row of a (n_rows, n_hex) count matrix, in bits."""
    totals = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = counts / np.where(totals > 0, totals, 1)
        terms = np.where(counts > 0, p * np.log2(np.where(p > 0, p, 1)), 0.0)
    return np.maximum(0.0, -terms.sum(axis=1))


def expected_entropies(beliefs, opponent):
    """Expected entropy over the target after asking `opponent` about each hex:
    an (n_hex,) array, entry h equal to expected_entropy_after(..., h)."""
    M, opps = beliefs["M"], beliefs["opponents"]
    combos, targets = beliefs["world_combos"], beliefs["world_targets"]
    n_hex = M.shape[1]
    k = opps.index(opponent)
    # yes[h, t] = worlds with target t in which opponent's clue allows hex h
    onehot = np.zeros((len(targets), n_hex))
    onehot[np.arange(len(targets)), targets] = 1.0
    yes = M[combos[:, k]].T.astype(float) @ onehot          # (n_hex, n_hex)
    no = np.bincount(targets, minlength=n_hex)[None, :] - yes
    total = len(targets)
    n_yes, n_no = yes.sum(axis=1), no.sum(axis=1)
    return n_yes / total * _row_entropy(yes) + n_no / total * _row_entropy(no)


def expected_entropy_after(beliefs, opponent, hex_idx):
    """Expected entropy over the target after asking `opponent` about hex."""
    return float(expected_entropies(beliefs, opponent)[hex_idx])


def greedy_choice(board, tokens, own_clue_id, player, legal_mask=None,
                  action_ids=None, search_threshold=0.9):
    """Greedy information-gain policy: search if confident, else best question.

    If legal_mask and action_ids (tuple -> action ID) are given, only legal
    moves are considered. Returns (choice, beliefs), where choice is
    ("search", hex), ("question", seat, hex), or None if no consistent
    worlds exist (a sign of a bug or a mistranscribed setup).
    """
    n_players = tokens.shape[0]

    def is_legal(key):
        if legal_mask is None or action_ids is None:
            return True
        return bool(legal_mask[action_ids[key]])

    b = compute_beliefs(board, tokens, own_clue_id, player)
    if not b["worlds"]:
        return None, b

    # Search if the most likely legal hex is likely enough
    tp = b["target_probs"]
    for h in np.argsort(-tp):
        if tp[h] == 0:
            break
        if is_legal(("search", int(h))):
            if tp[h] >= search_threshold:
                return ("search", int(h)), b
            break

    # Otherwise ask the question with the lowest expected entropy afterwards
    # (ties go to the first opponent, then the lowest hex, as before)
    best, best_h = None, np.inf
    for opp in b["opponents"]:
        offset = (opp - player) % n_players
        ok = [tokens[opp, h] == NONE                    # not already answered
              and is_legal(("question", offset, h)) for h in range(len(tp))]
        if not any(ok):
            continue
        eh = np.where(ok, expected_entropies(b, opp), np.inf)
        h = int(np.argmin(eh))
        if eh[h] < best_h:
            best, best_h = ("question", opp, h), eh[h]
    return best, b


if __name__ == "__main__":
    from Cryptid import Cryptid                  # imported here to avoid cycles

    game = Cryptid(n_players=3)
    state = game.new_game(seed=42)
    me = 0
    M = clue_matrix(state.board)

    for step in range(8):
        obs = game.observation(state, me)        # only what player 0 may see
        action, b = greedy_choice(obs["board_obj"], obs["tokens_raw"],
                                  obs["own_clue_id"], obs["seat"])
        tp = b["target_probs"]
        top = int(np.argmax(tp))
        print(f"step {step}: {len(b['worlds']):4d} worlds, "
              f"entropy {entropy(tp * len(b['worlds'])):.2f} bits, "
              f"best guess {game.grid.rc(top)} p={tp[top]:.2f}")
        if action[0] == "search":
            print(f"  -> search {game.grid.rc(action[1])}; "
                  f"correct: {action[1] == state.target}")
            break
        _, opp, h = action
        answer = M[CLUE_IDS.index(state.clues[opp]), h]   # truthful reply
        state.tokens[opp, h] = DISC if answer else CUBE
        print(f"  -> ask player {opp} about {game.grid.rc(h)}: "
              f"{'yes' if answer else 'no'}")
