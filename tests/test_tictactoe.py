import jax.numpy as jnp
import numpy as np

from games.tictactoe import TicTacToe
from games.tictactoe_solver import all_positions, optimal_moves, value

game = TicTacToe()


def play(moves):
    s = game.init()
    out = []
    for a in moves:
        s, r, d = game.step(s, jnp.int32(a))
        out.append((float(r), bool(d)))
    return s, out


def test_x_wins_row():
    s, out = play([0, 3, 1, 4, 2])
    assert out[-1] == (1.0, True)
    assert all(r == 0.0 and not d for r, d in out[:-1])
    assert int(s.winner) == 1


def test_o_wins_diagonal_and_reward_is_for_mover():
    s, out = play([1, 0, 2, 4, 5, 8])
    assert out[-1] == (1.0, True)
    assert int(s.winner) == -1


def test_draw():
    s, out = play([0, 1, 2, 4, 3, 5, 7, 6, 8])
    assert out[-1] == (0.0, True)
    assert int(s.winner) == 0


def test_legal_mask_and_canonical_observation():
    s, _ = play([4])
    legal = np.asarray(game.legal_actions(s))
    assert legal.sum() == 8 and not legal[4]
    obs = np.asarray(game.observation(s))  # O to move: X's stone is "theirs"
    assert obs[4] == 0 and obs[9 + 4] == 1
    assert int(game.to_play(s)) == 1


def test_solver():
    assert len(all_positions()) == 4520
    assert value((0,) * 9) == 0
    # X to move with two in a row must win.
    b = (1, 1, 0, -1, -1, 0, 0, 0, 0)
    assert value(b) == 1 and optimal_moves(b) == {2}
