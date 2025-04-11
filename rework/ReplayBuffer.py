# --- START OF FILE ReplayBuffer.py ---

from typing import NamedTuple, Tuple
import jax
import jax.numpy as jnp
from jax import lax, vmap
import chex
from functools import partial

# Assuming config.py is in the path and defines:
# IDT, FDT, UNVISITED, BufferConfig
from config import *

# --- Data Structures ---

@chex.dataclass(frozen=True)
class GameData:
    """Holds the data for a single completed game trajectory."""
    observations: chex.Array    # (game_length, obs_dim)
    actions: chex.Array         # (game_length,) - Action taken *at* step t
    rewards: chex.Array         # (game_length,) - Reward received *after* step t-1, for reaching state t
    root_policies: chex.Array   # (game_length, num_actions) - MCTS policy output at step t
    root_values: chex.Array     # (game_length,) - MCTS value output at step t
    game_length: IDT            # Scalar, actual number of steps in the game

@chex.dataclass(frozen=True)
class ReplayBuffer:
    """Stores game trajectories for MuZero training."""
    observations: chex.Array    # (buffer_size, max_game_len, obs_dim)
    actions: chex.Array         # (buffer_size, max_game_len)
    rewards: chex.Array         # (buffer_size, max_game_len)
    target_policies: chex.Array # (buffer_size, max_game_len, num_actions) - Renamed from policies
    root_values: chex.Array     # (buffer_size, max_game_len) - Renamed from values
    last_valid_index: chex.Array# (buffer_size,) - Index of the last valid step (game_length - 1)
    current_size: chex.Array    # Scalar () - Number of games currently stored
    last_written_idx: chex.Array# Scalar () - Index where the last game was written
    buffer_size: chex.Numeric   # Configuration: Max number of games
    max_game_len: chex.Numeric  # Configuration: Max steps per game

@chex.dataclass(frozen=True)
class TrainingBatch:
    """A batch of data sampled from the replay buffer for training."""
    # s_t, ..., s_{t+K}
    observations_traj: chex.Array # (batch_size, K+1, obs_dim) - K = unroll_steps
    # a_{t+1}, ..., a_{t+K}
    actions_traj: chex.Array      # (batch_size, K)
    # pi_t, ..., pi_{t+K-1}
    target_policies_traj: chex.Array # (batch_size, K, num_actions)
    # r_{t+1}, ..., r_{t+K}
    target_rewards_traj: chex.Array  # (batch_size, K) - Only immediate rewards needed for dynamics usually
    # z_t, ..., z_{t+K-1}
    target_values_traj: chex.Array   # (batch_size, K) - N-step calculated target values
    # Mask indicating valid steps in the unrolled trajectory (e.g., didn't go past game end)
    valid_mask: chex.Array        # (batch_size, K)


# --- Buffer Creation ---

def create_replay_buffer(config: BufferConfig) -> ReplayBuffer:
    """Initializes an empty replay buffer."""
    b_size = config.buffer_size
    g_len = config.max_game_len
    o_dim = config.obs_dim
    n_act = config.num_actions

    return ReplayBuffer(
        observations=jnp.zeros((b_size, g_len, o_dim), dtype=FDT),
        actions=jnp.full((b_size, g_len), UNVISITED, dtype=IDT),
        rewards=jnp.zeros((b_size, g_len), dtype=FDT), # Use 0 for padding rewards
        target_policies=jnp.zeros((b_size, g_len, n_act), dtype=FDT), # Use 0 padding
        root_values=jnp.zeros((b_size, g_len), dtype=FDT), # Use 0 for padding values
        last_valid_index=jnp.full((b_size,), UNVISITED, dtype=IDT),
        current_size=jnp.array(0, dtype=IDT),
        last_written_idx=jnp.array(UNVISITED, dtype=IDT), # Start at -1
        buffer_size=b_size,
        max_game_len=g_len
    )

# --- Adding Data ---

# In ReplayBuffer.py

# REMOVE @jax.jit if you haven't already
def add_game(buffer: ReplayBuffer, game_with_padding: GameData) -> ReplayBuffer:
    """
    Adds a completed game trajectory to the replay buffer.
    Accepts GameData where arrays might be padded up to max_steps_per_episode.
    Uses game_with_padding.game_length to slice the valid portion.
    """
    # game_length is the *actual* length of the valid data in the padded arrays
    game_len = game_with_padding.game_length
    chex.assert_rank(game_len, 0) # Should be scalar array
    max_buffer_len = buffer.max_game_len # Max length supported by buffer storage

    # Determine where to write in the buffer
    write_idx = (buffer.last_written_idx + 1) % buffer.buffer_size

    # Get concrete length for slicing input arrays and determining target length
    # Use .item() as this function is not JITted
    game_len_concrete = game_len.item()

    # Determine the length to copy - minimum of actual game length and buffer's max game length
    len_to_copy = min(game_len_concrete, max_buffer_len)

    # --- Create Target Padded Arrays for the Buffer Slot ---
    o_dim = buffer.observations.shape[-1]
    n_act = buffer.target_policies.shape[-1]
    obs_buffer_slot = jnp.zeros((max_buffer_len, o_dim), dtype=FDT)
    act_buffer_slot = jnp.full((max_buffer_len,), UNVISITED, dtype=IDT)
    rew_buffer_slot = jnp.zeros((max_buffer_len,), dtype=FDT)
    pol_buffer_slot = jnp.zeros((max_buffer_len, n_act), dtype=FDT)
    val_buffer_slot = jnp.zeros((max_buffer_len,), dtype=FDT)

    # --- Copy Valid Game Data from Input Arrays into Buffer Slot Arrays ---
    # Slice the *input* game_with_padding arrays using len_to_copy
    obs_buffer_slot = obs_buffer_slot.at[:len_to_copy].set(game_with_padding.observations[:len_to_copy])
    act_buffer_slot = act_buffer_slot.at[:len_to_copy].set(game_with_padding.actions[:len_to_copy])
    rew_buffer_slot = rew_buffer_slot.at[:len_to_copy].set(game_with_padding.rewards[:len_to_copy])
    pol_buffer_slot = pol_buffer_slot.at[:len_to_copy].set(game_with_padding.root_policies[:len_to_copy])
    val_buffer_slot = val_buffer_slot.at[:len_to_copy].set(game_with_padding.root_values[:len_to_copy])

    # --- Update buffer ---
    new_obs = buffer.observations.at[write_idx].set(obs_buffer_slot)
    new_act = buffer.actions.at[write_idx].set(act_buffer_slot)
    new_rew = buffer.rewards.at[write_idx].set(rew_buffer_slot)
    new_pol = buffer.target_policies.at[write_idx].set(pol_buffer_slot)
    new_val = buffer.root_values.at[write_idx].set(val_buffer_slot)
    # last_valid_index is based on len_to_copy
    new_last_valid = buffer.last_valid_index.at[write_idx].set(len_to_copy - 1)

    # Update buffer metadata
    new_current_size = jnp.minimum(buffer.current_size + 1, buffer.buffer_size)
    new_last_written_idx = write_idx

    return buffer.replace(
        observations=new_obs,
        actions=new_act,
        rewards=new_rew,
        target_policies=new_pol,
        root_values=new_val,
        last_valid_index=new_last_valid,
        current_size=new_current_size,
        last_written_idx=new_last_written_idx
    )

# --- Sampling Data ---

@partial(jax.jit, static_argnames=("batch_size", "unroll_steps", "n_step", "discount"))
def sample(
    buffer: ReplayBuffer,
    key: chex.PRNGKey,
    batch_size: int,
    unroll_steps: int, # K
    n_step: int,       # N
    discount: float
) -> Tuple[TrainingBatch, chex.PRNGKey]: # Return updated key if needed internally (or handle outside)
    """Samples a batch of trajectory segments for training, handling circular buffer."""

    # --- Ensure buffer has enough data (Basic JIT-compatible check) ---
    # A more robust check should ideally happen outside JIT before calling sample.
    can_sample = buffer.current_size > 0
    # If not usable, return empty/dummy batch? Or rely on caller check?
    # For now, assume caller ensures buffer.current_size >= 1

    key, game_key, time_key = jax.random.split(key, 3)

    # --- 1. Sample Logical Game Indices ---
    # Always sample a logical index from the available games [0, current_size - 1]
    sampled_logical_indices = jax.random.randint(
        game_key,
        shape=(batch_size,),
        minval=0,
        maxval=buffer.current_size # Exclusive maxval [0, current_size-1]
    )

    # --- 1b. Map Logical Indices to Physical Indices (Handles Circular Buffer) ---
    buffer_is_full = (buffer.current_size == buffer.buffer_size)

    # Define functions for lax.cond
    def map_indices_if_full(log_indices: chex.Array) -> chex.Array:
        # If buffer is full, map logical index `i` (0=oldest, B-1=newest)
        # to physical index `(last_written_idx + 1 + i) % buffer_size`
        physical_indices = (buffer.last_written_idx + 1 + log_indices) % buffer.buffer_size
        return physical_indices

    def use_indices_directly(log_indices: chex.Array) -> chex.Array:
        # If buffer is not full, logical index `i` is the physical index `i`
        return log_indices

    # Apply conditional mapping
    physical_game_indices = lax.cond(
        buffer_is_full,
        map_indices_if_full,   # Function to call if True (buffer full)
        use_indices_directly,  # Function to call if False (buffer not full)
        sampled_logical_indices # Argument to pass to the chosen function
    )
    # physical_game_indices now holds the correct indices to access the buffer arrays

    # --- 2. Sample Time Indices ---
    # Get the actual length of each sampled game using the *physical* indices
    game_lengths = buffer.last_valid_index[physical_game_indices] + 1 # Get L for each game
    # Ensure shapes match for assertion (or remove assertion in JIT)
    # chex.assert_equal_shape((game_lengths, physical_game_indices)) # Might fail under JIT if shapes are dynamic

    # Sample a start time 't' for each game segment
    # We need at least one observation, so sample t from [0, L-1]
    # Ensure maxval is non-negative for randint
    max_start_time = jnp.maximum(0, game_lengths - 1) # Max valid index 't'
    sampled_start_times = jax.random.randint(
        time_key,
        shape=(batch_size,),
        minval=0,
        # maxval is exclusive, so add 1. Ensure it's at least 1 if game_length > 0
        maxval=jnp.maximum(1, max_start_time + 1)
    )
    # Clip sampled time if game_length was somehow 0 (shouldn't happen)
    sampled_start_times = jnp.where(game_lengths > 0, sampled_start_times, 0)


    # --- 3. Gather Trajectory Data (Vectorized) ---
    # Use vmap to apply gathering logic per sample in the batch
    vectorized_gather = vmap(
        _gather_single_trajectory,
        # Map over physical game indices, start times, and game lengths
        in_axes=(0, 0, 0, None, None, None, None, None, None, None, None),
        out_axes=0 # Stack results along batch dimension
    )

    (
        observations_traj,       # (B, K+1, O)
        actions_traj,            # (B, K)
        target_rewards_traj,     # (B, K) - r_{t+1} to r_{t+K}
        target_policies_traj,    # (B, K, A) - pi_t to pi_{t+K-1}
        target_values_traj,      # (B, K) - z_t to z_{t+K-1}
        valid_mask               # (B, K)
    ) = vectorized_gather(
        physical_game_indices, # <<< Use the mapped physical indices
        sampled_start_times,
        game_lengths,           # Pass actual game lengths
        buffer.observations,    # (Buf, MaxT, O)
        buffer.actions,         # (Buf, MaxT)
        buffer.rewards,         # (Buf, MaxT)
        buffer.target_policies, # (Buf, MaxT, A)
        buffer.root_values,     # (Buf, MaxT)
        unroll_steps,           # K
        n_step,                 # N
        discount                # gamma
    )

    # --- 4. Construct Batch ---
    training_batch = TrainingBatch(
        observations_traj=observations_traj,
        actions_traj=actions_traj,
        target_policies_traj=target_policies_traj,
        target_rewards_traj=target_rewards_traj,
        target_values_traj=target_values_traj,
        valid_mask=valid_mask
    )

    # TODO: Handle case where buffer.current_size == 0 if necessary (return dummy batch?)

    return training_batch, key # Return key if stateful sampling needed later


# --- Helper for Sampling (Applied per batch element via vmap) ---

def _gather_single_trajectory(
    game_idx: IDT,              # Scalar index of the game in the buffer
    start_time: IDT,            # Scalar start time 't' within the game
    game_length: IDT,           # Scalar actual length 'L' of this game
    all_obs: chex.Array,        # (Buf, MaxT, O) - Full buffer data
    all_act: chex.Array,        # (Buf, MaxT)
    all_rew: chex.Array,        # (Buf, MaxT)
    all_pol: chex.Array,        # (Buf, MaxT, A)
    all_val: chex.Array,        # (Buf, MaxT)
    K: int,                     # Unroll steps
    N: int,                     # N-step return steps
    discount: float             # Discount factor gamma
) -> Tuple[chex.Array, chex.Array, chex.Array, chex.Array, chex.Array, chex.Array]:
    """Gathers data and computes targets for one trajectory segment."""

    max_game_len = all_obs.shape[1] # Get max_len from data

    # --- Indices needed relative to game start ---
    # Observations: t, t+1, ..., t+K => indices [start_time, start_time + K]
    obs_indices = start_time + jnp.arange(K + 1)
    # Actions: t+1, ..., t+K => indices [start_time + 1, start_time + K]
    act_indices = start_time + jnp.arange(1, K + 1)
    # Policies/Values/Targets: t, ..., t+K-1 => indices [start_time, start_time + K - 1]
    policy_val_indices = start_time + jnp.arange(K)
    # Rewards: t+1, ..., t+K => indices [start_time + 1, start_time + K] (same as actions)
    reward_indices = act_indices

    # --- Masking based on actual game length ---
    # Valid if index < game_length AND index < max_game_len
    obs_valid = (obs_indices < game_length) & (obs_indices < max_game_len)
    act_valid = (act_indices < game_length) & (act_indices < max_game_len)
    policy_val_valid = (policy_val_indices < game_length) & (policy_val_indices < max_game_len)
    reward_valid = act_valid # Rewards share validity with actions

    # --- Gather Data with Masking/Padding ---
    # Use valid indices, gather from buffer, pad with 0 otherwise
    # Observations: s_t to s_{t+K}
    obs_traj = jnp.take(all_obs[game_idx], obs_indices, axis=0, mode='clip') # Clip ensures valid index
    obs_traj = jnp.where(obs_valid[:, None], obs_traj, 0.0) # Apply mask

    # Actions: a_{t+1} to a_{t+K}
    act_traj = jnp.take(all_act[game_idx], act_indices, axis=0, mode='clip')
    act_traj = jnp.where(act_valid, act_traj, UNVISITED) # Mask, pad with UNVISITED

    # Policies: pi_t to pi_{t+K-1}
    pol_traj = jnp.take(all_pol[game_idx], policy_val_indices, axis=0, mode='clip')
    pol_traj = jnp.where(policy_val_valid[:, None], pol_traj, 0.0) # Mask, pad with 0

    # Rewards (immediate): r_{t+1} to r_{t+K}
    rew_traj = jnp.take(all_rew[game_idx], reward_indices, axis=0, mode='clip')
    rew_traj = jnp.where(reward_valid, rew_traj, 0.0) # Mask, pad with 0

    # --- Calculate N-step Target Values (z_t to z_{t+K-1}) ---
    # Use lax.scan for the sequential dependency in target calculation
    def compute_target_scan_body(carry_bootstrap_val, k):
        # k ranges from 0 to K-1
        # target_value_k = 0.0 # Reset for each step k
        current_time_base = start_time + k # This is 't' for the k-th target z_k

        # Calculate sum of discounted rewards for N steps
        n_indices = current_time_base + jnp.arange(1, N + 1) # r_{t+1} ... r_{t+N}
        n_valid = (n_indices < game_length) & (n_indices < max_game_len)
        n_rewards = jnp.take(all_rew[game_idx], n_indices, axis=0, mode='clip')
        n_rewards = jnp.where(n_valid, n_rewards, 0.0)

        discounts = jnp.power(discount, jnp.arange(N)) # gamma^0 to gamma^{N-1}
        reward_sum = jnp.sum(discounts * n_rewards)

        # Calculate bootstrap value
        bootstrap_idx = current_time_base + N # s_{t+N}
        bootstrap_valid = (bootstrap_idx < game_length) & (bootstrap_idx < max_game_len)
        bootstrap_val = jnp.take(all_val[game_idx], bootstrap_idx, axis=0, mode='clip')
        bootstrap_val = jnp.where(bootstrap_valid, bootstrap_val, 0.0) # Use 0 if state is terminal/invalid

        # Combine rewards and bootstrap value
        target_value_k = reward_sum + (discount**N) * bootstrap_val

        # The 'carry' isn't really needed here, just passing dummy state
        # The output of the scan body is the calculated target for step k
        return carry_bootstrap_val, target_value_k

    # Initial carry for scan (not used meaningfully here)
    init_carry = 0.0
    # Scan over the K steps for which we need targets
    _, target_values_scan = lax.scan(compute_target_scan_body, init_carry, jnp.arange(K))
    # target_values_scan has shape (K,)

    # Mask the calculated targets based on policy validity (target z_k is valid if state s_k was valid)
    target_values_traj = jnp.where(policy_val_valid, target_values_scan, 0.0)

    # Define the valid mask for the output batch (steps 0 to K-1)
    # A step is valid if the policy/value at that step was valid
    output_valid_mask = policy_val_valid # Shape (K,)

    # Return all gathered/calculated components
    return (
        obs_traj,           # (K+1, O)
        act_traj,           # (K,)
        rew_traj,           # (K,)
        pol_traj,           # (K, A)
        target_values_traj, # (K,)
        output_valid_mask   # (K,) - Mask for the K steps (t to t+K-1)
    )

# --- END OF FILE ReplayBuffer.py ---