"""Representation (h), dynamics (g) and prediction (f) networks.

Values and rewards are scalars squashed to [-1, 1] with tanh, which is enough for
board games with win/draw/loss outcomes. All functions accept arbitrary leading
batch dimensions.
"""
from typing import Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from muzero.config import MuZeroConfig


def scale_hidden(x: jax.Array) -> jax.Array:
    """Min-max normalise the latent state to [0, 1] (MuZero appendix G)."""
    lo = x.min(axis=-1, keepdims=True)
    hi = x.max(axis=-1, keepdims=True)
    return (x - lo) / (hi - lo + 1e-6)


class MLP(nn.Module):
    width: int
    depth: int = 2

    @nn.compact
    def __call__(self, x):
        for _ in range(self.depth):
            x = nn.relu(nn.LayerNorm()(nn.Dense(self.width)(x)))
        return x


class MuZeroNet(nn.Module):
    num_actions: int
    hidden_size: int
    width: int
    obs_rank: int = 1  # trailing observation dims, flattened before the MLP

    def setup(self):
        self.repr_trunk = MLP(self.width)
        self.repr_out = nn.Dense(self.hidden_size)
        self.dyn_trunk = MLP(self.width)
        self.dyn_state = nn.Dense(self.hidden_size)
        self.dyn_reward = nn.Dense(1)
        self.pred_trunk = MLP(self.width)
        self.pred_policy = nn.Dense(self.num_actions)
        self.pred_value = nn.Dense(1)

    def _predict(self, s):
        x = self.pred_trunk(s)
        return self.pred_policy(x), jnp.tanh(self.pred_value(x)[..., 0])

    def initial_inference(self, obs):
        """h + f: observation -> (latent, policy_logits, value)."""
        x = obs.reshape(obs.shape[: obs.ndim - self.obs_rank] + (-1,))
        s = scale_hidden(self.repr_out(self.repr_trunk(x)))
        logits, value = self._predict(s)
        return s, logits, value

    def recurrent_inference(self, s, action):
        """g + f: (latent, action) -> (next_latent, reward, policy_logits, value)."""
        a = jax.nn.one_hot(action, self.num_actions)
        x = self.dyn_trunk(jnp.concatenate([s, a], axis=-1))
        next_s = scale_hidden(self.dyn_state(x))
        reward = jnp.tanh(self.dyn_reward(x)[..., 0])
        logits, value = self._predict(next_s)
        return next_s, reward, logits, value

    def __call__(self, obs, action):
        s, _, _ = self.initial_inference(obs)
        return self.recurrent_inference(s, action)


def make_network(num_actions: int, obs_shape: Tuple[int, ...], cfg: MuZeroConfig) -> MuZeroNet:
    return MuZeroNet(num_actions=num_actions, hidden_size=cfg.hidden_size,
                     width=cfg.width, obs_rank=len(obs_shape))


def init_params(net: MuZeroNet, obs_shape, key):
    obs = jnp.zeros(obs_shape, jnp.float32)
    return net.init(key, obs, jnp.zeros((), jnp.int32))["params"]
