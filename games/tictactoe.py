"""Pure-JAX Tic-Tac-Toe implementing the muzero Game protocol.

Board cells: +1 = X, -1 = O, 0 = empty. X moves first.
"""
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

LINES = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8],
                  [0, 3, 6], [1, 4, 7], [2, 5, 8],
                  [0, 4, 8], [2, 4, 6]], dtype=np.int32)


class TTTState(struct.PyTreeNode):
    board: jax.Array    # [9] int32
    player: jax.Array   # [] int32, +1 (X) or -1 (O) to move
    done: jax.Array     # [] bool
    winner: jax.Array   # [] int32, +1 / -1 / 0 (draw or ongoing)


class TicTacToe:
    num_actions = 9
    obs_shape = (18,)
    max_moves = 9
    num_players = 2

    def init(self, key=None) -> TTTState:
        return TTTState(board=jnp.zeros(9, jnp.int32), player=jnp.int32(1),
                        done=jnp.bool_(False), winner=jnp.int32(0))

    def from_board(self, board) -> TTTState:
        """Build a state from a 9-cell board (player to move inferred from piece counts)."""
        board = np.asarray(board, np.int32)
        player = 1 if (board == 1).sum() == (board == -1).sum() else -1
        w = winner_of(board)
        done = w != 0 or (board != 0).all()
        return TTTState(board=jnp.asarray(board), player=jnp.int32(player),
                        done=jnp.bool_(done), winner=jnp.int32(w))

    def step(self, state: TTTState, action):
        board = state.board.at[action].set(state.player)
        won = jnp.any(jnp.all(board[LINES] == state.player, axis=1))
        full = jnp.all(board != 0)
        done = won | full
        reward = jnp.where(won, 1.0, 0.0).astype(jnp.float32)
        new = TTTState(board=board, player=-state.player, done=done,
                       winner=jnp.where(won, state.player, 0).astype(jnp.int32))
        return new, reward, done

    def observation(self, state: TTTState):
        """Canonical view: plane 0 = my stones, plane 1 = opponent stones."""
        mine = (state.board == state.player).astype(jnp.float32)
        theirs = (state.board == -state.player).astype(jnp.float32)
        return jnp.concatenate([mine, theirs])

    def legal_actions(self, state: TTTState):
        return (state.board == 0) & ~state.done

    def to_play(self, state: TTTState):
        return jnp.where(state.player == 1, 0, 1).astype(jnp.int32)


def winner_of(board) -> int:
    """+1 / -1 if that player has three in a row, else 0 (numpy, for tools/solver)."""
    b = np.asarray(board)
    for line in LINES:
        s = b[line].sum()
        if s == 3:
            return 1
        if s == -3:
            return -1
    return 0


def render(board) -> str:
    sym = {1: "X", -1: "O", 0: "."}
    b = [sym[int(v)] for v in np.asarray(board)]
    return "\n".join(" ".join(b[r * 3:r * 3 + 3]) for r in range(3))
