from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax import lax
import chex
from config import *

@chex.dataclass(frozen=True)
class ReplayBuffer:
    observations: chex.Array    # (buffer_size, max_game_len, obs_dim)
    actions: chex.Array         # (buffer_size, max_game_len)
    rewards: chex.Array         # (buffer_size, max_game_len)
    policies: chex.Array        # (buffer_size, max_game_len, num_actions)
    values: chex.Array          # (buffer_size, max_game_len)
    last_move_idx: chex.Array   # (buffer_size) - actual game lengths
    last_game_idx: chex.Array   # (,) - number of games stored per batch

def create_replay_buffer(config: BufferConfig):
    buffer_size = config.buffer_size
    max_game_len = config.max_game_len
    obs_dim = config.obs_dim
    num_actions = config.num_actions

    return ReplayBuffer(
        observations=jnp.full((buffer_size, max_game_len, obs_dim), UNVISITED, dtype=FDT),
        # Verify the dtype
        actions = jnp.full((buffer_size, max_game_len), UNVISITED, dtype=IDT),
        rewards = jnp.zeros((buffer_size, max_game_len), dtype=FDT),
        policies = jnp.full((buffer_size, max_game_len, num_actions), UNVISITED, dtype=FDT),
        values = jnp.zeros((buffer_size, max_game_len), dtype=FDT),
        # Check dtype
        last_move_idx = jnp.full(buffer_size, UNVISITED, dtype=IDT),
        # Scalar array
        last_game_idx = jnp.array(UNVISITED, dtype=idt)
    )

# @jax.jit
def reset_replay_buffer():
    pass

# @jax.jit
def add_step():
    pass

# @jax.jit
def end_game():
    pass

# @jax.jit
def sample():
    pass