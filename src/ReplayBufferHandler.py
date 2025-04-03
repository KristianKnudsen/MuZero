from typing import NamedTuple
import jax
import jax.numpy as jnp

class BatchedReplayBuffer(NamedTuple):
    observations: jnp.ndarray    # (batch_size, buffer_size, max_game_len, obs_dim)
    actions: jnp.ndarray         # (batch_size, buffer_size, max_game_len)
    rewards: jnp.ndarray         # (batch_size, buffer_size, max_game_len)
    policies: jnp.ndarray        # (batch_size, buffer_size, max_game_len, num_actions)
    values: jnp.ndarray          # (batch_size, buffer_size, max_game_len)
    last_move_idx: jnp.ndarray         # (batch_size, buffer_size) - actual game lengths
    last_game_idx: jnp.ndarray     # (batch_size,) - number of games stored per batch

def create_batched_replay_buffer(batch_size, buffer_size, max_game_len, obs_dim, num_actions):
    return BatchedReplayBuffer(
        observations=jnp.zeros((batch_size, buffer_size, max_game_len, obs_dim), dtype=jnp.float32),
        actions=jnp.zeros((batch_size, buffer_size, max_game_len), dtype=jnp.int32),
        rewards=jnp.zeros((batch_size, buffer_size, max_game_len), dtype=jnp.float32),
        policies=jnp.zeros((batch_size, buffer_size, max_game_len, num_actions), dtype=jnp.float32),
        values=jnp.zeros((batch_size, buffer_size, max_game_len), dtype=jnp.float32),
        last_move_idx=jnp.full((batch_size, buffer_size), -1, dtype=jnp.int32),
        last_game_idx=jnp.zeros((batch_size,), dtype=jnp.int32),
    )

@jax.jit
def reset_batched_replay_buffer(buffer: BatchedReplayBuffer) -> BatchedReplayBuffer:
    return buffer._replace(
        observations=jnp.zeros_like(buffer.observations),
        actions=jnp.zeros_like(buffer.actions),
        rewards=jnp.zeros_like(buffer.rewards),
        policies=jnp.zeros_like(buffer.policies),
        values=jnp.zeros_like(buffer.values),
        last_move_idx=jnp.full_like(buffer.last_move_idx, -1),
        last_game_idx=jnp.zeros_like(buffer.last_game_idx)
    )

@jax.jit
def _add_single_game(observations, actions, rewards, policies, values,
                     last_move_idx, last_game_idx,
                     obs, action, reward, policy, value, terminated):

    move_idx = last_move_idx[last_game_idx] - terminated + 1
    g_m_idx = (last_game_idx, move_idx)

    observations = observations.at[g_m_idx].set(obs)
    actions = actions.at[g_m_idx].set(action)
    rewards = rewards.at[g_m_idx].set(reward)
    policies = policies.at[g_m_idx].set(policy)
    values = values.at[g_m_idx].set(value)
    last_move_idx = last_move_idx.at[last_game_idx].set(move_idx)

    return observations, actions, rewards, policies, values, last_move_idx

@jax.jit
def add_games(buffer: BatchedReplayBuffer,
              obs, actions, rewards, policys, values, terminated_masks):

    o, a, r, p, v, l = jax.vmap(_add_single_game)(
        buffer.observations,
        buffer.actions,
        buffer.rewards,
        buffer.policies,
        buffer.values,
        buffer.last_move_idx,
        buffer.last_game_idx,

        obs, actions, rewards, policys, values, terminated_masks
    )

    return buffer._replace(
        observations=o,
        actions=a,
        rewards=r,
        policies=p,
        values=v,
        last_move_idx=l
    )

@jax.jit
def end_games_batch(buffer):
    # Should contain additional logic such as saving and handling full buffers etc later.
    return buffer._replace(last_game_idx=buffer.last_game_idx+1)

class SampledBatch(NamedTuple):
    obs: jnp.ndarray             # (n, obs_dim)
    actions: jnp.ndarray         # (n, unroll_steps)
    rewards: jnp.ndarray         # (n, unroll_steps)
    policies: jnp.ndarray        # (n, unroll_steps, num_actions)
    value_target: jnp.ndarray    # (n,)
    valid_mask: jnp.ndarray      # (n, unroll_steps)

import jax
import jax.numpy as jnp
from jax import lax
from typing import NamedTuple

class SampledBatch(NamedTuple):
    obs: jnp.ndarray
    actions: jnp.ndarray
    rewards: jnp.ndarray
    policies: jnp.ndarray
    value_target: jnp.ndarray
    valid_mask: jnp.ndarray

def sample_batch(
    buffer,               # your BatchedReplayBuffer
    rng: jax.Array,
    n: int,
    unroll_steps: int,
    td_steps: int,
    discount: float,
):
    """
    Sample n items from the buffer, each unrolled for `unroll_steps`.
    Use dynamic slicing (lax.dynamic_slice) to avoid shape errors.
    """
    batch_size, buffer_size, max_game_len, obs_dim = buffer.observations.shape
    num_actions = buffer.policies.shape[-1]
    total_games = batch_size * buffer_size

    rng, game_rng, time_rng = jax.random.split(rng, 3)

    # 1. sample which games
    flat_idx = jax.random.randint(game_rng, (n,), 0, total_games)
    b_idx = flat_idx // buffer_size
    g_idx = flat_idx % buffer_size

    # 2. sample a valid start time
    last_t = buffer.last_move_idx[b_idx, g_idx]  # shape: (n,)
    # can't start beyond (last_t - unroll_steps)
    max_start = jnp.clip(last_t - unroll_steps, 0, max_game_len - unroll_steps)
    t_idx = jax.random.randint(time_rng, (n,), 0, max_start + 1)

    def get_sample(b, g, t, last_t):
        """
        Gathers a single sample from the buffer:
        - obs at index (t)
        - unroll of length unroll_steps for actions, rewards, policies
        - mask to handle partial episode
        - TD target for value
        """
        # obs is single-index => direct indexing is okay, because (b, g, t) is a single int
        obs = buffer.observations[b, g, t]  # shape: (obs_dim,)

        # dynamic_slice for [t : t+unroll_steps]
        actions = lax.dynamic_slice(buffer.actions[b, g], (t,), (unroll_steps,))
        rewards = lax.dynamic_slice(buffer.rewards[b, g], (t,), (unroll_steps,))
        # policies => shape: (max_game_len, num_actions)
        policies = lax.dynamic_slice(
            buffer.policies[b, g],
            (t, 0),
            (unroll_steps, num_actions)
        )

        # Mask: how many steps remain until the game ends?
        # If last_t=15 and t=10 => valid_len = 6 means we have steps 10..15
        # unroll_steps=8 => only 6 are valid
        valid_len = jnp.maximum(0, last_t - t + 1)
        step_range = jnp.arange(unroll_steps)
        valid_mask = (step_range < valid_len).astype(jnp.float32)  # shape: (unroll_steps,)

        # Compute the multi-step value target
        # We'll gather td_steps rewards => [t : t+td_steps]
        # or fewer if near episode end
        rewards_td = lax.dynamic_slice(buffer.rewards[b, g], (t,), (td_steps,))

        # If t+td_steps < max_game_len, bootstrap from buffer.values[b, g, t+td_steps]
        # else 0
        in_bounds = (t + td_steps) < max_game_len
        # read the single value at index (t + td_steps)
        possible_bootstrap = lax.dynamic_slice(buffer.values[b, g], (t + td_steps,), (1,))
        bootstrap_value = jnp.where(in_bounds, possible_bootstrap[0], 0.0)

        # discounted sum of rewards
        discount_factors = discount ** jnp.arange(td_steps)
        discounted_rewards = jnp.sum(rewards_td * discount_factors)

        value_target = discounted_rewards + (discount ** td_steps) * bootstrap_value

        return obs, actions, rewards, policies, value_target, valid_mask

    # 3. vmap the gather logic
    obs, actions, rewards, policies, value_target, mask = jax.vmap(get_sample)(
        b_idx, g_idx, t_idx, last_t
    )

    return SampledBatch(
        obs=obs,
        actions=actions,
        rewards=rewards,
        policies=policies,
        value_target=value_target,
        valid_mask=mask
    )
