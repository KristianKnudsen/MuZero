import numpy as np

from muzero.config import MuZeroConfig
from muzero.replay import ReplayBuffer, compute_value_targets


def test_value_targets_two_player_signs():
    reward = np.array([0, 0, 0, 0, 1.0, 0, 0, 0, 0])
    to_play = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0])
    z = compute_value_targets(reward, np.zeros(9), to_play, 5, td_steps=9, discount=1.0)
    np.testing.assert_allclose(z[:5], [1, -1, 1, -1, 1])


def test_value_targets_bootstrap():
    reward = np.zeros(6)
    root_value = np.array([0, 0, 0.5, 0, 0, 0])
    to_play = np.array([0, 1, 0, 1, 0, 1])
    z = compute_value_targets(reward, root_value, to_play, 6, td_steps=2, discount=1.0)
    assert z[0] == 0.5  # same player at t+2


def make_traj(n, T=9, A=9):
    obs = np.zeros((1, T, 18), np.float32)
    action = np.arange(T, dtype=np.int32)[None]
    reward = np.zeros((1, T), np.float32)
    reward[0, n - 1] = 1.0
    policy = np.full((1, T, A), 1.0 / A, np.float32)
    root_value = np.zeros((1, T), np.float32)
    to_play = (np.arange(T) % 2)[None].astype(np.int32)
    valid = (np.arange(T) < n)[None]
    return obs, action, reward, policy, root_value, to_play, valid


def test_sample_absorbing_past_end():
    cfg = MuZeroConfig(buffer_games=4, unroll_steps=5)
    buf = ReplayBuffer(cfg, (18,), 9, 9)
    buf.add(make_traj(5))
    b = buf.sample(500)
    assert b.actions.shape == (500, 5) and b.target_value.shape == (500, 6)
    for i in range(500):
        mask = b.policy_mask[i]
        n_in = int(mask.sum())
        # Values beyond the end are 0, inside the game they alternate +-1.
        assert np.all(b.target_value[i, n_in:] == 0)
        assert np.all(np.abs(b.target_value[i, :n_in]) == 1)
        # The last move's reward is the only non-zero reward target.
        assert b.target_reward[i, 0] == 0
        assert b.target_reward[i].sum() in (0.0, 1.0)
