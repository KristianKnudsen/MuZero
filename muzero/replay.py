"""Replay buffer of whole games, with MuZero training targets computed at insert time.

Targets for an unroll starting at position t, step k = 0..K:
  value[k]   n-step return from the POV of the player to move at t+k
             (sum of rewards signed by who received them + bootstrapped root value)
  reward[k]  reward for the action taken at t+k-1 (k >= 1), from the mover's POV
  policy[k]  MCTS visit distribution at t+k
Beyond the end of the game the state is absorbing: value 0, reward 0, no policy loss,
and the unrolled actions are random.
"""
from typing import NamedTuple

import numpy as np

from muzero.config import MuZeroConfig


class Batch(NamedTuple):
    obs: np.ndarray            # [B, *obs_shape]      observation at t
    actions: np.ndarray        # [B, K]               a_t .. a_{t+K-1}
    target_value: np.ndarray   # [B, K+1]
    target_reward: np.ndarray  # [B, K+1]  (index 0 unused)
    target_policy: np.ndarray  # [B, K+1, A]
    policy_mask: np.ndarray    # [B, K+1]  1 where a policy target exists


def compute_value_targets(reward, root_value, to_play, length, td_steps, discount):
    """n-step value targets for one game (arrays of length >= `length`)."""
    z = np.zeros(len(reward), np.float32)
    for t in range(length):
        g = 0.0
        for i in range(td_steps):
            j = t + i
            if j >= length:
                break
            sgn = 1.0 if to_play[j] == to_play[t] else -1.0
            g += (discount ** i) * sgn * reward[j]
        j = t + td_steps
        if j < length:
            sgn = 1.0 if to_play[j] == to_play[t] else -1.0
            g += (discount ** td_steps) * sgn * root_value[j]
        z[t] = g
    return z


class ReplayBuffer:
    def __init__(self, cfg: MuZeroConfig, obs_shape, num_actions, max_moves, seed=0):
        self.cfg = cfg
        self.K = cfg.unroll_steps
        self.A = num_actions
        self.td_steps = cfg.td_steps or max_moves
        T = max_moves + self.K + 1  # padded so indexing past the end is always valid
        G = cfg.buffer_games
        self.obs = np.zeros((G, max_moves) + tuple(obs_shape), np.float32)
        self.actions = np.zeros((G, T), np.int32)
        self.rewards = np.zeros((G, T), np.float32)
        self.values = np.zeros((G, T), np.float32)
        self.policies = np.zeros((G, T, num_actions), np.float32)
        self.lengths = np.zeros(G, np.int32)
        self.size = 0
        self.next = 0
        self.rng = np.random.default_rng(seed)

    def add(self, traj):
        """Add a batch of self-play trajectories (numpy-convertible Trajectories)."""
        traj = [np.asarray(x) for x in traj]
        obs, action, reward, policy, root_value, to_play, valid = traj
        for b in range(obs.shape[0]):
            n = int(valid[b].sum())
            if n == 0:
                continue
            i = self.next
            self.obs[i] = 0
            self.obs[i, :n] = obs[b, :n]
            self.actions[i] = self.rng.integers(0, self.A, size=self.actions.shape[1])
            self.actions[i, :n] = action[b, :n]
            self.rewards[i] = 0
            self.rewards[i, :n] = reward[b, :n]
            self.values[i] = 0
            self.values[i, :n] = compute_value_targets(
                reward[b], root_value[b], to_play[b], n, self.td_steps, self.cfg.discount)[:n]
            self.policies[i] = 0
            self.policies[i, :n] = policy[b, :n]
            self.lengths[i] = n
            self.next = (self.next + 1) % len(self.lengths)
            self.size = min(self.size + 1, len(self.lengths))

    def sample(self, batch_size) -> Batch:
        g = self.rng.integers(0, self.size, size=batch_size)
        t = (self.rng.random(batch_size) * self.lengths[g]).astype(np.int32)
        k = np.arange(self.K + 1)
        idx = t[:, None] + k[None, :]                      # [B, K+1]
        gi = g[:, None]
        in_game = idx < self.lengths[g][:, None]
        rew_idx = np.maximum(idx - 1, 0)
        target_reward = np.where(k[None, :] > 0, self.rewards[gi, rew_idx], 0.0)
        return Batch(
            obs=self.obs[g, t],
            actions=self.actions[gi, idx[:, :-1]],
            target_value=self.values[gi, idx],
            target_reward=target_reward.astype(np.float32),
            target_policy=self.policies[gi, idx],
            policy_mask=in_game.astype(np.float32),
        )
