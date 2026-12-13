"""MCTS with a hand-written perfect *model* (no learning) must find wins and blocks."""
import jax
import jax.numpy as jnp
import numpy as np

from games.tictactoe import LINES, TicTacToe
from muzero.config import MuZeroConfig
from muzero.mcts import make_batched_search
from muzero.network import MuZeroNet


class TrueModelNet:
    """Duck-types MuZeroNet.apply. Hidden = [canonical board (9), done flag].

    Value is always 0 (uninformed) so the search must discover results via rewards.
    """

    def apply(self, variables, *args, method):
        if method is MuZeroNet.initial_inference:
            (obs,) = args
            h = jnp.concatenate([obs[:9] - obs[9:], jnp.zeros(1)])
            return h, jnp.zeros(9), jnp.float32(0)
        h, a = args
        board, done = h[:9], h[9] > 0
        illegal = board[a] != 0
        nb = board.at[a].set(1.0)
        won = jnp.any(jnp.all(nb[LINES] == 1.0, axis=1))
        full = jnp.all(nb != 0)
        reward = jnp.where(done, 0.0, jnp.where(illegal, -1.0, jnp.where(won, 1.0, 0.0)))
        next_done = done | illegal | won | full
        next_h = jnp.concatenate([jnp.where(done | illegal, board, -nb), next_done[None].astype(jnp.float32)])
        return next_h, reward, jnp.zeros(9), jnp.float32(0)


def search_move(board, sims=200):
    game = TicTacToe()
    cfg = MuZeroConfig(num_simulations=sims)
    search = make_batched_search(TrueModelNet(), cfg, 9, 2)
    s = game.from_board(board)
    obs = game.observation(s)[None]
    legal = game.legal_actions(s)[None]
    res = search(None, obs, legal, jax.random.split(jax.random.PRNGKey(0), 1), False)
    policy = np.asarray(res.policy[0])
    assert abs(policy.sum() - 1) < 1e-5
    assert np.all(policy[~np.asarray(legal[0])] == 0)
    return int(policy.argmax()), float(res.value[0])


def test_takes_immediate_win():
    move, v = search_move([1, 1, 0, -1, -1, 0, 0, 0, 0])
    assert move == 2 and v > 0.5


def test_blocks_immediate_loss():
    move, _ = search_move([1, 0, 0, -1, -1, 0, 0, 0, 1])
    assert move == 5


def test_o_takes_win():
    move, v = search_move([1, 1, 0, -1, -1, 0, 1, 0, 0])  # O to move, wins at 5
    assert move == 5 and v > 0.5
