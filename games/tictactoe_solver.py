"""Exact minimax solver and perfect-play evaluation for Tic-Tac-Toe.

Used only to *evaluate* the agent; MuZero never sees it.
"""
from functools import lru_cache
from typing import Callable, Dict, Tuple

import numpy as np

from games.tictactoe import winner_of

Board = Tuple[int, ...]


def to_move(board: Board) -> int:
    return 1 if sum(1 for v in board if v == 1) == sum(1 for v in board if v == -1) else -1


def is_terminal(board: Board) -> bool:
    return winner_of(board) != 0 or all(v != 0 for v in board)


@lru_cache(maxsize=None)
def value(board: Board) -> int:
    """Game value from the POV of the player to move: +1 win, 0 draw, -1 loss."""
    w = winner_of(board)
    if w != 0:
        return 1 if w == to_move(board) else -1
    moves = [i for i in range(9) if board[i] == 0]
    if not moves:
        return 0
    p = to_move(board)
    return max(-value(board[:i] + (p,) + board[i + 1:]) for i in moves)


def optimal_moves(board: Board):
    p = to_move(board)
    moves = [i for i in range(9) if board[i] == 0]
    scores = {i: -value(board[:i] + (p,) + board[i + 1:]) for i in moves}
    best = max(scores.values())
    return {i for i, s in scores.items() if s == best}


def all_positions():
    """Every reachable non-terminal position (4520 of them)."""
    seen, stack = set(), [(0,) * 9]
    while stack:
        b = stack.pop()
        if b in seen or is_terminal(b):
            continue
        seen.add(b)
        p = to_move(b)
        stack.extend(b[:i] + (p,) + b[i + 1:] for i in range(9) if b[i] == 0)
    return sorted(seen)


def _child(board: Board, i: int) -> Board:
    return board[:i] + (to_move(board),) + board[i + 1:]


def exhaustive_results(policy: Dict[Board, int], agent: int):
    """Agent (fixed deterministic policy) vs EVERY possible opponent line.

    Returns (wins, draws, losses) counted over all leaves of the game tree.
    """
    counts = np.zeros(3, np.int64)  # win, draw, loss

    def rec(b):
        w = winner_of(b)
        if w != 0 or all(v != 0 for v in b):
            counts[0 if w == agent else 2 if w == -agent else 1] += 1
            return
        if to_move(b) == agent:
            rec(_child(b, policy[b]))
        else:
            for i in range(9):
                if b[i] == 0:
                    rec(_child(b, i))

    rec((0,) * 9)
    return tuple(int(c) for c in counts)


def agent_reachable(policy: Dict[Board, int]):
    """Positions where the agent must move, reachable against any opponent, either side."""
    out = set()
    for agent in (1, -1):
        stack = [(0,) * 9]
        while stack:
            b = stack.pop()
            if is_terminal(b):
                continue
            if to_move(b) == agent:
                out.add(b)
                stack.append(_child(b, policy[b]))
            else:
                stack.extend(_child(b, i) for i in range(9) if b[i] == 0)
    return out


def evaluate_policy(policy: Dict[Board, int], positions=None, rng_seed=0, random_games=1000):
    """All perfect-play metrics for a deterministic position -> move policy."""
    positions = positions or all_positions()
    optimal_all = np.mean([policy[b] in optimal_moves(b) for b in positions])
    reach = agent_reachable(policy)
    optimal_reach = np.mean([policy[b] in optimal_moves(b) for b in reach])
    as_x = exhaustive_results(policy, 1)
    as_o = exhaustive_results(policy, -1)

    # Self-play from the empty board.
    b = (0,) * 9
    while not is_terminal(b):
        b = _child(b, policy[b])
    selfplay_outcome = winner_of(b)

    # Against a uniformly random opponent.
    rng = np.random.default_rng(rng_seed)
    rand = np.zeros(3, np.int64)
    for g in range(random_games):
        agent = 1 if g % 2 == 0 else -1
        b = (0,) * 9
        while not is_terminal(b):
            if to_move(b) == agent:
                b = _child(b, policy[b])
            else:
                b = _child(b, int(rng.choice([i for i in range(9) if b[i] == 0])))
        w = winner_of(b)
        rand[0 if w == agent else 2 if w == -agent else 1] += 1

    return {
        "optimal_all": float(optimal_all),          # over all 4520 positions
        "optimal_reachable": float(optimal_reach),  # positions the agent can actually face
        "reachable_positions": len(reach),
        "exhaustive_as_X": as_x,                    # (wins, draws, losses) vs every opponent line
        "exhaustive_as_O": as_o,
        "selfplay_winner": int(selfplay_outcome),   # 0 = draw
        "vs_random": tuple(int(c) for c in rand),   # (wins, draws, losses)
    }


def is_perfect(m) -> bool:
    return (m["optimal_reachable"] == 1.0 and m["exhaustive_as_X"][2] == 0
            and m["exhaustive_as_O"][2] == 0 and m["selfplay_winner"] == 0)


def policy_table(act: Callable, game, positions=None) -> Dict[Board, int]:
    """Query a batched `act(obs[B], legal[B]) -> actions[B]` on every position."""
    import jax
    import jax.numpy as jnp
    from games.tictactoe import TTTState
    positions = positions or all_positions()  # all non-terminal
    boards = np.array(positions, np.int32)
    n = len(positions)
    stacked = TTTState(board=jnp.asarray(boards),
                       player=jnp.asarray([to_move(b) for b in positions], jnp.int32),
                       done=jnp.zeros(n, bool), winner=jnp.zeros(n, jnp.int32))
    obs = jax.vmap(game.observation)(stacked)
    legal = jax.vmap(game.legal_actions)(stacked)
    actions = np.asarray(act(obs, legal))
    return {b: int(a) for b, a in zip(positions, actions)}
