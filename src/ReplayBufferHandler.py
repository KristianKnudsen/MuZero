from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax import lax
from functools import partial

class BatchedReplayBuffer(NamedTuple):
    observations: jnp.ndarray    # (batch_size, buffer_size, max_game_len, obs_dim)
    actions: jnp.ndarray         # (batch_size, buffer_size, max_game_len)
    rewards: jnp.ndarray         # (batch_size, buffer_size, max_game_len)
    policies: jnp.ndarray        # (batch_size, buffer_size, max_game_len, num_actions)
    values: jnp.ndarray          # (batch_size, buffer_size, max_game_len) # Stored MCTS root values
    last_move_idx: jnp.ndarray   # (batch_size, buffer_size) - index of the *last valid move* in the game (game length - 1)
    last_game_idx: jnp.ndarray   # (batch_size,) - index of the last game added *to this batch slot*
    current_game_step: jnp.ndarray # (batch_size,) - tracks current step within the active game for each batch element

def create_batched_replay_buffer(batch_size, buffer_size, max_game_len, obs_dim, num_actions):
    return BatchedReplayBuffer(
        observations=jnp.zeros((batch_size, buffer_size, max_game_len, obs_dim), dtype=jnp.float32),
        actions=jnp.zeros((batch_size, buffer_size, max_game_len), dtype=jnp.int32),
        rewards=jnp.zeros((batch_size, buffer_size, max_game_len), dtype=jnp.float32),
        policies=jnp.zeros((batch_size, buffer_size, max_game_len, num_actions), dtype=jnp.float32),
        values=jnp.zeros((batch_size, buffer_size, max_game_len), dtype=jnp.float32),
        last_move_idx=jnp.full((batch_size, buffer_size), -1, dtype=jnp.int32),
        last_game_idx=jnp.zeros((batch_size,), dtype=jnp.int32), # Start at game index 0
        current_game_step=jnp.zeros((batch_size,), dtype=jnp.int32) # Start at step 0
    )

# No JIT on reset typically needed
def reset_batched_replay_buffer(buffer: BatchedReplayBuffer) -> BatchedReplayBuffer:
    # Recreate buffer to ensure all state is reset correctly
    batch_size, buffer_size, max_game_len, obs_dim = buffer.observations.shape
    num_actions = buffer.policies.shape[-1]
    return create_batched_replay_buffer(batch_size, buffer_size, max_game_len, obs_dim, num_actions)


@jax.jit
def _add_single_transition( # Renamed for clarity
    observations, actions, rewards, policies, values, # Buffer fields
    current_game_idx, current_step_idx,               # Current indices
    obs, action, reward, policy, value):              # Data to add
    """Adds a single transition for one batch element."""

    # Indices to write to: (game_idx, step_idx)
    write_idx = (current_game_idx, current_step_idx)

    observations = observations.at[write_idx].set(obs)
    actions = actions.at[write_idx].set(action)
    rewards = rewards.at[write_idx].set(reward)
    policies = policies.at[write_idx].set(policy)
    values = values.at[write_idx].set(value)

    return observations, actions, rewards, policies, values

# Not JITting add_games as it updates buffer state sequentially per step
def add_games_step(buffer: BatchedReplayBuffer,
                   obs, actions_taken, rewards_received, policies_target, values_target,
                   terminated_masks # Mask indicating if game was *already* terminated before this step
                   ) -> BatchedReplayBuffer:
    """
    Adds the data from a single step of interaction across the batch.
    Handles potential overwrites using buffer indices.
    """
    batch_size = buffer.observations.shape[0]
    buffer_size = buffer.observations.shape[1]
    max_game_len = buffer.observations.shape[2]

    # Get current game index and step index for each batch element
    current_g_indices = buffer.last_game_idx % buffer_size # Wrap around buffer
    current_s_indices = buffer.current_game_step

    # Only add data for games that are not already terminated *before* this step
    # and ensure we don't exceed max_game_len
    active_mask = (terminated_masks == 0) & (current_s_indices < max_game_len)

    # Prepare data, masking out inactive elements (replace with zeros or existing data)
    # Use jnp.where for conditional selection based on active_mask
    obs_to_add = jnp.where(active_mask[:, None, None], obs[:, None, None], buffer.observations[jnp.arange(batch_size), current_g_indices, current_s_indices][:, None, None]) # Requires careful broadcasting/indexing
    # Simpler: vmap over a function that selects based on the mask
    def select_data(mask, data, default): return jnp.where(mask, data, default)

    obs_final = jax.vmap(select_data, in_axes=(0, 0, 0))(active_mask, obs, buffer.observations[jnp.arange(batch_size), current_g_indices, current_s_indices])
    act_final = jax.vmap(select_data, in_axes=(0, 0, 0))(active_mask, actions_taken, buffer.actions[jnp.arange(batch_size), current_g_indices, current_s_indices])
    rew_final = jax.vmap(select_data, in_axes=(0, 0, 0))(active_mask, rewards_received, buffer.rewards[jnp.arange(batch_size), current_g_indices, current_s_indices])
    pol_final = jax.vmap(select_data, in_axes=(0, 0, 0))(active_mask, policies_target, buffer.policies[jnp.arange(batch_size), current_g_indices, current_s_indices])
    val_final = jax.vmap(select_data, in_axes=(0, 0, 0))(active_mask, values_target, buffer.values[jnp.arange(batch_size), current_g_indices, current_s_indices])

    # Use vmap for the core update logic across the batch dimension
    o, a, r, p, v = jax.vmap(_add_single_transition)(
        buffer.observations, buffer.actions, buffer.rewards, buffer.policies, buffer.values,
        current_g_indices, current_s_indices,
        obs_final, act_final, rew_final, pol_final, val_final
    )

    # Increment step counter only for active games
    next_step = buffer.current_game_step + active_mask.astype(jnp.int32)

    # Update the buffer state
    new_buffer = buffer._replace(
        observations=o, actions=a, rewards=r, policies=p, values=v,
        current_game_step=next_step
    )
    return new_buffer


# Not JITting - this marks the logical end of a game batch element
def end_game_batch_element(buffer: BatchedReplayBuffer, batch_idx: int, final_step_idx: int):
    """Updates indices for a specific batch element when its game ends."""
    buffer_size = buffer.observations.shape[1]
    current_g_idx = buffer.last_game_idx[batch_idx] % buffer_size

    # Store the index of the last valid step for this game
    new_last_move_idx = buffer.last_move_idx.at[batch_idx, current_g_idx].set(final_step_idx)

    # Increment the game counter for this batch element
    new_last_game_idx = buffer.last_game_idx.at[batch_idx].add(1)

    # Reset the step counter for the next game in this batch element
    new_current_game_step = buffer.current_game_step.at[batch_idx].set(0)

    return buffer._replace(
        last_move_idx=new_last_move_idx,
        last_game_idx=new_last_game_idx,
        current_game_step=new_current_game_step
    )

class SampledBatch(NamedTuple):
    obs: jnp.ndarray             # (n, obs_dim)          - Initial state s_t for the sample
    actions: jnp.ndarray         # (n, unroll_steps)     - Actions a_t to a_{t+K-1}
    rewards: jnp.ndarray         # (n, unroll_steps)     - Rewards r_{t+1} to r_{t+K}
    policies: jnp.ndarray        # (n, unroll_steps, num_actions) - Policy targets pi_t to pi_{t+K-1}
    value_targets: jnp.ndarray   # (n, unroll_steps)     - Value targets z_t to z_{t+K-1}
    valid_mask: jnp.ndarray      # (n, unroll_steps)     - Mask indicating valid steps in the sample

def sample_batch(
    buffer: BatchedReplayBuffer,
    rng: jnp.ndarray,
    n: int,              # Number of samples to draw (batch size for training)
    unroll_steps: int,   # K: Number of steps to unroll in the model
    td_steps: int,       # N: Number of steps for N-step return calculation
    discount: float
) -> SampledBatch:
    """Samples training batches efficiently from the replay buffer."""
    batch_size, buffer_size, max_game_len, obs_dim = buffer.observations.shape
    num_actions = buffer.policies.shape[-1]

    # --- 1. Select Valid Starting Points (b_idx, g_idx, t_idx) ---
    # Select only from games that have finished and have enough length.
    # Flatten last_move_idx and filter out invalid games (-1 or too short)
    valid_game_mask = buffer.last_move_idx != -1 # Shape (batch_size, buffer_size)
    game_lengths = buffer.last_move_idx + 1      # Shape (batch_size, buffer_size)

    # Ensure we can sample t such that t + unroll_steps is possible (even if invalid later)
    # t can range from 0 to last_move_idx
    valid_start_mask = valid_game_mask & (game_lengths > 0) # At least one step needed

    # Get indices where valid_start_mask is True
    b_valid_indices, g_valid_indices = jnp.where(valid_start_mask)
    num_valid_games = b_valid_indices.shape[0]

    # Sample N game indices uniformly from the valid games
    # Handle edge case where num_valid_games is 0
    rng, game_sample_rng = jax.random.split(rng)
    sampled_indices = jax.random.randint(game_sample_rng, (n,), 0, jnp.maximum(1, num_valid_games)) # Avoid randint(0,0)

    # Select the corresponding batch and game indices
    # Use modulo just in case num_valid_games was 0 and we sampled index 0
    b_idx = b_valid_indices[sampled_indices % jnp.maximum(1, num_valid_games)]
    g_idx = g_valid_indices[sampled_indices % jnp.maximum(1, num_valid_games)]

    # Get the actual length (last move index) for the selected games
    last_t = buffer.last_move_idx[b_idx, g_idx] # Shape (n,)

    # Sample the starting time step 't' for each selected game
    # t should be between 0 and last_t inclusive.
    rng, t_sample_rng = jax.random.split(rng)
    t_idx = jax.random.randint(t_sample_rng, (n,), 0, last_t + 1) # Shape (n,)

    # --- 2. Gather Sampled Data using vmap and lax.dynamic_slice ---
    def get_single_sample(b, g, t, game_last_t):
        # game_last_t is the index of the last move in this specific game
        game_len = game_last_t + 1

        # Initial observation s_t
        obs_t = buffer.observations[b, g, t]

        # Actions a_t to a_{t+K-1}
        # Pad with zeros if we go beyond game length
        actions_slice = lax.dynamic_slice(buffer.actions[b, g], (t,), (unroll_steps,))
        # Rewards r_{t+1} to r_{t+K}
        rewards_slice = lax.dynamic_slice(buffer.rewards[b, g], (t,), (unroll_steps,))
        # Policy targets pi_t to pi_{t+K-1}
        policies_slice = lax.dynamic_slice(buffer.policies[b, g], (t, 0), (unroll_steps, num_actions))

        # Valid mask: indicates steps k=0..K-1 where t+k is a valid step within the game
        steps_indices = t + jnp.arange(unroll_steps) # Indices t, t+1, ..., t+K-1
        valid_mask = (steps_indices <= game_last_t).astype(jnp.float32) # Check against last move index

        # --- 3. Calculate N-step Value Targets (z_t to z_{t+K-1}) ---
        def compute_value_target_for_step(k, _):
            # Calculate target z_{t+k} for the state s_{t+k}
            current_t = t + k # Index of the state for which we compute the target

            # Sum discounted rewards from r_{t+k+1} up to r_{t+k+N}
            rewards_start_idx = current_t
            rewards_for_calc = lax.dynamic_slice(buffer.rewards[b, g], (rewards_start_idx,), (td_steps,)) # r_{t+k+1} ... r_{t+k+N}

            # Calculate discounts: discount^0, discount^1, ..., discount^{N-1}
            discounts = discount ** jnp.arange(td_steps)

            # Mask rewards and discounts for steps that go beyond actual game end
            steps_in_game = jnp.arange(td_steps)
            reward_indices = rewards_start_idx + steps_in_game # Indices in buffer: t+k, ..., t+k+N-1
            reward_mask = (reward_indices <= game_last_t).astype(jnp.float32)

            discounted_rewards = jnp.sum(rewards_for_calc * discounts * reward_mask)

            # Bootstrap index: t+k+N
            bootstrap_idx = current_t + td_steps

            # Get bootstrap value V(s_{t+k+N}) from stored MCTS values
            # Use 0.0 if bootstrap index is beyond game end
            bootstrap_value = jnp.where(
                bootstrap_idx <= game_last_t,
                buffer.values[b, g, bootstrap_idx],
                0.0
            )

            # Final N-step target: sum of discounted rewards + discounted bootstrap value
            z_target = discounted_rewards + (discount ** td_steps) * bootstrap_value

            # Ensure target is 0 if the state s_{t+k} itself was already terminal/invalid
            # This is handled by the outer valid_mask multiplication after the loop.
            # We compute the target assuming the state was valid.

            return k + 1, z_target # Pass target back

        # Use scan to compute targets for k=0..K-1
        _, value_targets = lax.scan(compute_value_target_for_step, 0, xs=None, length=unroll_steps)

        # Return all components for this single sample
        return obs_t, actions_slice, rewards_slice, policies_slice, value_targets, valid_mask

    # Vmap over the selected (b, g, t, last_t) indices
    obs, actions, rewards, policies, value_targets, mask = jax.vmap(get_single_sample)(
        b_idx, g_idx, t_idx, last_t
    )

    # Mask the calculated value targets based on the valid_mask for the sequence
    value_targets_masked = value_targets * mask

    return SampledBatch(
        obs=obs,                # (n, obs_dim)
        actions=actions,        # (n, unroll_steps)
        rewards=rewards,        # (n, unroll_steps)
        policies=policies,      # (n, unroll_steps, num_actions)
        value_targets=value_targets_masked, # (n, unroll_steps) - N-step targets z_t..z_{t+K-1}
        valid_mask=mask         # (n, unroll_steps)
    )