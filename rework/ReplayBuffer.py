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

    
    len_for_rewards = min(game_len_concrete + 1, max_buffer_len)
    # Copy slice [0:len_for_rewards] from input rewards to the buffer slot.
    # This includes index L if len_for_rewards > L.
    rew_buffer_slot = rew_buffer_slot.at[:len_for_rewards].set(game_with_padding.rewards[:len_for_rewards])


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
) -> Tuple[TrainingBatch, chex.PRNGKey]:
    """Samples a batch of trajectory segments for training, handling circular buffer."""
    can_sample = buffer.current_size > 0
    key, game_key, time_key = jax.random.split(key, 3)

    sampled_logical_indices = jax.random.randint(
        game_key, shape=(batch_size,), minval=0, maxval=buffer.current_size
    )

    buffer_is_full = (buffer.current_size == buffer.buffer_size)
    def map_indices_if_full(log_indices: chex.Array) -> chex.Array:
        return (buffer.last_written_idx + 1 + log_indices) % buffer.buffer_size
    def use_indices_directly(log_indices: chex.Array) -> chex.Array:
        return log_indices
    physical_game_indices = lax.cond(
        buffer_is_full, map_indices_if_full, use_indices_directly, sampled_logical_indices
    )

    game_lengths = buffer.last_valid_index[physical_game_indices] + 1 # L
    max_start_time = jnp.maximum(0, game_lengths - 1)
    sampled_start_times = jax.random.randint(
        time_key, shape=(batch_size,), minval=0, maxval=jnp.maximum(1, max_start_time + 1)
    )
    sampled_start_times = jnp.where(game_lengths > 0, sampled_start_times, 0)

    vectorized_gather = vmap(
        _gather_single_trajectory,
        in_axes=(0, 0, 0, None, None, None, None, None, None, None, None),
        out_axes=0
    )

    (
        observations_traj,
        actions_traj,
        target_rewards_traj,
        target_policies_traj,
        target_values_traj,
        valid_mask
    ) = vectorized_gather(
        physical_game_indices,
        sampled_start_times,
        game_lengths,
        buffer.observations,    # (Buf, MaxT, O)
        buffer.actions,         # (Buf, MaxT)
        buffer.rewards,         # (Buf, MaxT)
        buffer.target_policies, # (Buf, MaxT, A)
        buffer.root_values,     # (Buf, MaxT)
        unroll_steps,           # K
        n_step,                 # N
        discount                # gamma
    )

    training_batch = TrainingBatch(
        observations_traj=observations_traj,
        actions_traj=actions_traj,
        target_policies_traj=target_policies_traj,
        target_rewards_traj=target_rewards_traj,
        target_values_traj=target_values_traj,
        valid_mask=valid_mask
    )

    return training_batch, key

'''def _gather_single_trajectory(
    game_idx: IDT,              # Scalar index of the game in the buffer
    start_time: IDT,            # Scalar start time 't' within the game
    game_length: IDT,           # Scalar actual length 'L' of the game (last valid state index is L-1)
    all_obs: chex.Array,        # Full buffer observations (Buf, MaxT, O)
    all_act: chex.Array,        # Full buffer actions (Buf, MaxT) - a_i stored at index i
    all_rew: chex.Array,        # Full buffer rewards (Buf, MaxT) - r_i stored at index i
    all_pol: chex.Array,        # Full buffer policies (Buf, MaxT, A) - pi_i stored at index i
    all_val: chex.Array,        # Full buffer root values (Buf, MaxT) - v_i stored at index i
    K: int,                     # Unroll steps
    N: int,                     # N-step return steps
    discount: float             # Discount factor gamma
) -> Tuple[chex.Array, chex.Array, chex.Array, chex.Array, chex.Array, chex.Array]:
    """Gathers data for one trajectory segment and computes N-step targets."""

    max_game_len = all_obs.shape[1] # Max length stored in buffer

    # --- Calculate Indices Relative to Game Start ---
    # Indices for states s_t, s_{t+1}, ..., s_{t+K}
    obs_indices_k = start_time + jnp.arange(K + 1)
    # Indices for states s_t, s_{t+1}, ..., s_{t+K-1} (used for actions, policies, values, rewards)
    state_indices_k = start_time + jnp.arange(K)
    # Indices for actions a_{t+1}, ..., a_{t+K}
    act_indices_k_plus_1 = start_time + jnp.arange(1, K + 1)
    # Indices for rewards r_{t+1}, ..., r_{t+K}
    rew_indices_k_plus_1 = act_indices_k_plus_1
    # Indices for policies pi_t, ..., pi_{t+K-1}
    pol_indices_k = state_indices_k
    # Indices for stored values v_t, ..., v_{t+K-1} (used only inside N-step calc)
    # val_indices_k = state_indices # Not explicitly needed here

    # --- Determine Validity Masks ---
    # Mask for states s_t, ..., s_{t+K-1}: True if k < L and k < MaxT
    state_valid = (state_indices_k < game_length) & (state_indices_k < max_game_len)
    # Mask for observations s_t, ..., s_{t+K}: True if k < L and k < MaxT
    obs_valid = (obs_indices_k < game_length) & (obs_indices_k < max_game_len)
    # Mask for action/reward indices a_i / r_i (indices t+1..t+K): True if i <= L and i < MaxT
    # (Action a_i exists if state s_{i-1} existed; Reward r_i is received entering state s_i)
    act_rew_indices_valid = (act_indices_k_plus_1 <= game_length) & (act_indices_k_plus_1 < max_game_len)

    # Combined mask for actions/rewards: Must come from a valid state AND have a valid index itself
    action_reward_mask = state_valid & act_rew_indices_valid

    # --- Gather Trajectory Data ---
    # Observations s_t .. s_{t+K}
    obs_traj = jnp.take(all_obs[game_idx], obs_indices_k, axis=0, mode='clip')
    obs_traj = jnp.where(obs_valid[:, None], obs_traj, 0.0) # Mask invalid observations

    # Actions a_{t+1} .. a_{t+K}
    act_traj = jnp.take(all_act[game_idx], act_indices_k_plus_1, axis=0, mode='clip')
    act_traj = jnp.where(action_reward_mask, act_traj, UNVISITED) # Mask invalid actions

    # Policies pi_t .. pi_{t+K-1}
    pol_traj = jnp.take(all_pol[game_idx], pol_indices_k, axis=0, mode='clip')
    pol_traj = jnp.where(state_valid[:, None], pol_traj, 0.0) # Mask invalid policies

    # Rewards r_{t+1} .. r_{t+K} (used for N-step target AND dynamics loss)
    rew_traj = jnp.take(all_rew[game_idx], rew_indices_k_plus_1, axis=0, mode='clip')
    rew_traj = jnp.where(action_reward_mask, rew_traj, 0.0) # Mask invalid rewards

    # --- Compute N-step Value Targets (z_t to z_{t+K-1}) ---
    def compute_target_scan_body(carry_unused, k):
        # Calculate target z_k for state s_{start_time + k}
        current_time_base = start_time + k # Time index 't' for this iteration

        # Calculate sum of discounted rewards r_{t+1} to r_{t+N}
        n_reward_indices = current_time_base + jnp.arange(1, N + 1)
        # Reward r_i is valid if index i <= L and i < MaxT
        n_reward_valid = (n_reward_indices <= game_length) & (n_reward_indices < max_game_len)
        n_rewards = jnp.take(all_rew[game_idx], n_reward_indices, axis=0, mode='clip')
        n_rewards = jnp.where(n_reward_valid, n_rewards, 0.0) # Zero out invalid rewards
        discounts = jnp.power(discount, jnp.arange(N))
        reward_sum = jnp.sum(discounts * n_rewards)

        # Get bootstrap value v_{t+N}
        bootstrap_idx = current_time_base + N
        # Value v_i is valid if state s_i existed (i.e., i < L) and index is within buffer bounds
        bootstrap_valid = (bootstrap_idx < game_length) & (bootstrap_idx < max_game_len)
        raw_bootstrap_val = jnp.take(all_val[game_idx], bootstrap_idx, axis=0, mode='clip')
        raw_bootstrap_val = jnp.where(bootstrap_valid, raw_bootstrap_val, 0.0) # Zero out invalid value

        # Adjust bootstrap value for player perspective if N is odd (for zero-sum games)
        flip_multiplier = jnp.where(N % 2 == 1, -1.0, 1.0).astype(FDT)
        adjusted_bootstrap_val = flip_multiplier * raw_bootstrap_val

        # Calculate final N-step target z_k
        target_value_k = reward_sum + (discount**N) * adjusted_bootstrap_val
        return carry_unused, target_value_k

    # Use lax.scan to compute targets z_t to z_{t+K-1}
    _, target_values_scan = lax.scan(compute_target_scan_body, 0.0, jnp.arange(K)) # Shape (K,)

    # Mask the computed targets based on state validity s_t .. s_{t+K-1}
    target_values_traj = jnp.where(state_valid, target_values_scan, 0.0)

    # --- Final Output Mask ---
    # The final validity mask corresponds to states s_t to s_{t+K-1}
    output_valid_mask = state_valid.astype(jnp.bool_)

    return (
        obs_traj,           # (K+1, O)  - s_t to s_{t+K}
        act_traj,           # (K,)      - a_{t+1} to a_{t+K}
        rew_traj,           # (K,)      - r_{t+1} to r_{t+K} (immediate rewards)
        pol_traj,           # (K, A)    - pi_t to pi_{t+K-1}
        target_values_traj, # (K,)      - z_t to z_{t+K-1}
        output_valid_mask   # (K,)      - Mask for steps t to t+K-1
    )'''


# --- START OF FILE ReplayBuffer.py ---
# ... (imports, dataclasses, create_replay_buffer, add_game, sample remain the same) ...

# --- Trajectory Gathering and Target Computation (FINAL ATTEMPT) ---
def _gather_single_trajectory(
    game_idx: IDT,
    start_time: IDT,            # t
    game_length: IDT,           # L
    all_obs: chex.Array,
    all_act: chex.Array,        # all_act[k] stores action a_{k+1}
    all_rew: chex.Array,        # all_rew[k] stores reward r_k
    all_pol: chex.Array,        # all_pol[k] stores policy pi_k
    all_val: chex.Array,        # all_val[k] stores value v_k
    K: int,                     # Unroll steps
    N: int,                     # N-step (only needed if using N-step targets)
    discount: float             # Discount (only needed if using N-step targets)
) -> Tuple[chex.Array, chex.Array, chex.Array, chex.Array, chex.Array, chex.Array]:
    """
    Gathers data for one trajectory segment. FINAL VERSION.
    Ensures correct alignment between states, actions, rewards, and targets.
    Value target is the stored MCTS root value v_k.
    Reward target is the immediate reward r_{k+1}.
    """
    max_game_len = all_obs.shape[1]

    # --- Indices ---
    # Indices for states s_t, ..., s_{t+K}
    obs_indices = start_time + jnp.arange(K + 1)
    # Indices for states s_t, ..., s_{t+K-1} (used for policy, value targets, and action/reward validity)
    state_indices = start_time + jnp.arange(K)
    # Indices to fetch actions a_{t+1}, ..., a_{t+K} (stored at buffer indices t, ..., t+K-1)
    action_fetch_indices = start_time + jnp.arange(K)
    # Indices to fetch rewards r_{t+1}, ..., r_{t+K} (stored at buffer indices t+1, ..., t+K)
    reward_fetch_indices = start_time + jnp.arange(1, K + 1)

    # --- Validity Masks ---
    # Mask for states s_t .. s_{t+K-1}: True if index < L
    state_mask = (state_indices < game_length) & (state_indices < max_game_len)
    # Mask for observations s_t .. s_{t+K}: True if index < L
    obs_mask = (obs_indices < game_length) & (obs_indices < max_game_len)
    # Mask for reward indices r_{t+1}..r_{t+K}: True if index <= L
    reward_indices_mask = (reward_fetch_indices <= game_length) & (reward_fetch_indices < max_game_len)

    # --- Gather Data ---
    # Observations s_t .. s_{t+K}
    obs_traj = jnp.take(all_obs[game_idx], obs_indices, axis=0, mode='clip')
    obs_traj = jnp.where(obs_mask[:, None], obs_traj, 0.0)

    # Actions a_{t+1} .. a_{t+K} (fetch from indices t..t+K-1)
    act_traj = jnp.take(all_act[game_idx], action_fetch_indices, axis=0, mode='clip')
    # Action a_{k+1} (at index k in act_traj) is valid if state s_k was valid
    act_traj = jnp.where(state_mask, act_traj, UNVISITED)

    # Rewards r_{t+1} .. r_{t+K} (fetch from indices t+1..t+K)
    rew_traj = jnp.take(all_rew[game_idx], reward_fetch_indices, axis=0, mode='clip')
    # Reward r_{k+1} (at index k in rew_traj) is valid if state s_k was valid AND reward index is valid
    rew_traj = jnp.where(state_mask & reward_indices_mask, rew_traj, 0.0)

    # Policies pi_t .. pi_{t+K-1} (fetch from indices t..t+K-1)
    pol_traj = jnp.take(all_pol[game_idx], state_indices, axis=0, mode='clip')
    pol_traj = jnp.where(state_mask[:, None], pol_traj, 0.0)

    # Target Values v_t .. v_{t+K-1} (MCTS targets, fetch from indices t..t+K-1)
    target_values_traj = jnp.take(all_val[game_idx], state_indices, axis=0, mode='clip')
    target_values_traj = jnp.where(state_mask, target_values_traj, 0.0)

    # --- Final Output Mask ---
    # The mask corresponds to the validity of states s_t .. s_{t+K-1}
    output_valid_mask = state_mask.astype(jnp.bool_)

    return (
        obs_traj,           # (K+1, O)  s_t .. s_{t+K}
        act_traj,           # (K,)      a_{t+1} .. a_{t+K}
        rew_traj,           # (K,)      r_{t+1} .. r_{t+K}  (TARGET FOR REWARD LOSS)
        pol_traj,           # (K, A)    pi_t .. pi_{t+K-1} (TARGET FOR POLICY LOSS)
        target_values_traj, # (K,)      v_t .. v_{t+K-1}  (TARGET FOR VALUE LOSS)
        output_valid_mask   # (K,)      Mask for steps t..t+K-1
    )
# --- END OF REVISED _gather_single_trajectory ---