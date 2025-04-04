from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax import lax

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
def _add_single_obs(observations, actions, rewards, policies, values,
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
              obs, actions, rewards, policies, values, terminated_masks):

    o, a, r, p, v, l = jax.vmap(_add_single_obs)(
        buffer.observations,
        buffer.actions,
        buffer.rewards,
        buffer.policies,
        buffer.values,
        buffer.last_move_idx,
        buffer.last_game_idx,

        obs, actions, rewards, policies, values, terminated_masks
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

def sample_batch(
    buffer,
    rng: jnp.ndarray,
    n: int,
    unroll_steps: int,
    td_steps: int,
    discount: float,
    lambda_: float = 1.0
) -> SampledBatch:
    batch_size, buffer_size, max_game_len, obs_dim = buffer.observations.shape
    num_actions = buffer.policies.shape[-1]
    total_games = batch_size * buffer_size

    rng, rng_game, rng_t = jax.random.split(rng, 3)

    flat_idx = jax.random.randint(rng_game, (n,), 0, total_games)
    b_idx = flat_idx // buffer_size
    g_idx = flat_idx % buffer_size

    last_t = buffer.last_move_idx[b_idx, g_idx]
    t_idx = jax.random.randint(rng_t, (n,), 0, last_t + 1)

    def get_sample(b, g, t, last_t):
        obs = buffer.observations[b, g, t]
        actions = lax.dynamic_slice(buffer.actions[b, g], (t,), (unroll_steps,))
        rewards = lax.dynamic_slice(buffer.rewards[b, g], (t,), (unroll_steps,))
        policies = lax.dynamic_slice(buffer.policies[b, g], (t, 0), (unroll_steps, num_actions))

        valid_len = jnp.maximum(0, last_t - t + 1)
        step_range = jnp.arange(unroll_steps)
        valid_mask = (step_range < valid_len).astype(jnp.float32)

        def compute_value_target(i, carry):
            _, value_array = carry

            # t+k index
            tk = t + i

            # rewards from t+k to t+k+td_steps
            r_slice = lax.dynamic_slice(buffer.rewards[b, g], (tk,), (td_steps,))
            d = jnp.maximum(0, jnp.minimum(td_steps, last_t - tk + 1))

            discount_factors = discount ** jnp.arange(td_steps)
            r_mask = (jnp.arange(td_steps) < d).astype(jnp.float32)
            discounted_rewards = jnp.sum(r_slice * r_mask * discount_factors)

            bootstrap_ok = (tk + td_steps) <= last_t
            bootstrap = jnp.where(bootstrap_ok, buffer.values[b, g, tk + td_steps], 0.0)
            z_boot = discounted_rewards + jnp.where(d == td_steps, (discount ** td_steps) * bootstrap, 0.0)

            # Stored z_sampled
            z_sampled = buffer.values[b, g, tk]

            # Mix
            z_final = lambda_ * z_sampled + (1.0 - lambda_) * z_boot

            # Mask for early termination
            valid = tk <= last_t
            z_final = jnp.where(valid, z_final, 0.0)

            return (i+1, value_array.at[i].set(z_final))

        _, value_targets = lax.fori_loop(
            0, unroll_steps, compute_value_target,
            (0, jnp.zeros((unroll_steps,), dtype=jnp.float32))
        )

        return obs, actions, rewards, policies, value_targets, valid_mask

    obs, actions, rewards, policies, value_target, mask = jax.vmap(get_sample)(
        b_idx, g_idx, t_idx, last_t
    )

    return SampledBatch(
        obs=obs,                # (n, obs_dim)
        actions=actions,        # (n, unroll_steps)
        rewards=rewards,        # (n, unroll_steps)
        policies=policies,      # (n, unroll_steps, num_actions)
        value_target=value_target,  # (n, unroll_steps)
        valid_mask=mask         # (n, unroll_steps)
    )
