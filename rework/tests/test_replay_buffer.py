# --- START OF FILE test_replay_buffer.py ---

import pytest
import jax
import jax.numpy as jnp
import chex
import collections
from functools import partial
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import *
from ReplayBuffer import (
    create_replay_buffer,
    add_game,
    sample,
    ReplayBuffer,
    GameData,
    TrainingBatch
)

TEST_BUFFER_SIZE = 5
TEST_MAX_GAME_LEN = 10
TEST_OBS_DIM = 8
TEST_NUM_ACTIONS = 4
TEST_GAME_LEN_SHORT = 6
TEST_GAME_LEN_FULL = TEST_MAX_GAME_LEN

@pytest.fixture
def buffer_config() -> BufferConfig:
    return BufferConfig(
        buffer_size=TEST_BUFFER_SIZE,
        max_game_len=TEST_MAX_GAME_LEN,
        obs_dim=TEST_OBS_DIM,
        num_actions=TEST_NUM_ACTIONS
    )

@pytest.fixture
def initial_key() -> chex.PRNGKey:
    return jax.random.PRNGKey(0)

@pytest.fixture
def empty_buffer(buffer_config: BufferConfig) -> ReplayBuffer:
    return create_replay_buffer(buffer_config)

@pytest.fixture
def dummy_game_data_fn():
    def _create_game(game_len: int, start_val: float = 0.0) -> GameData:
        game_len = min(game_len, TEST_MAX_GAME_LEN)
        if game_len <= 0:
            return GameData(
                observations=jnp.zeros((TEST_MAX_GAME_LEN, TEST_OBS_DIM), dtype=FDT),
                actions=jnp.full((TEST_MAX_GAME_LEN,), UNVISITED, dtype=IDT),
                rewards=jnp.zeros((TEST_MAX_GAME_LEN,), dtype=FDT),
                root_policies=jnp.zeros((TEST_MAX_GAME_LEN, TEST_NUM_ACTIONS), dtype=FDT),
                root_values=jnp.zeros((TEST_MAX_GAME_LEN,), dtype=FDT),
                game_length=jnp.array(0, dtype=IDT)
            )

        steps = jnp.arange(game_len)
        obs_ingame = jnp.stack([jnp.full((TEST_OBS_DIM,), start_val + i, dtype=FDT) for i in steps], axis=0)
        act_ingame = (steps % TEST_NUM_ACTIONS).astype(IDT)
        pol_ingame = jax.nn.softmax(jnp.stack([jnp.arange(TEST_NUM_ACTIONS) + i for i in steps], axis=0).astype(FDT), axis=-1)
        val_ingame = (steps * 0.05 + start_val * 0.05).astype(FDT)

        reward_indices = jnp.arange(1, game_len + 1)
        rew_values = (reward_indices * 0.1 + start_val * 0.1).astype(FDT)
        rew_padded = jnp.zeros((TEST_MAX_GAME_LEN,), dtype=FDT)
        upper_bound = min(game_len + 1, TEST_MAX_GAME_LEN)
        rew_padded = rew_padded.at[1 : upper_bound].set(rew_values[:upper_bound-1])

        obs_pad = jnp.zeros((TEST_MAX_GAME_LEN, TEST_OBS_DIM), dtype=FDT).at[:game_len].set(obs_ingame)
        act_pad = jnp.full((TEST_MAX_GAME_LEN,), UNVISITED, dtype=IDT).at[:game_len].set(act_ingame)
        pol_pad = jnp.zeros((TEST_MAX_GAME_LEN, TEST_NUM_ACTIONS), dtype=FDT).at[:game_len].set(pol_ingame)
        val_pad = jnp.zeros((TEST_MAX_GAME_LEN,), dtype=FDT).at[:game_len].set(val_ingame)

        return GameData(
            observations=obs_pad, actions=act_pad, rewards=rew_padded,
            root_policies=pol_pad, root_values=val_pad,
            game_length=jnp.array(game_len, dtype=IDT)
        )
    return _create_game

# === Tests ===

def test_create_replay_buffer_structure_and_types(empty_buffer: ReplayBuffer, buffer_config: BufferConfig):
    B, T, O, A = buffer_config.buffer_size, buffer_config.max_game_len, buffer_config.obs_dim, buffer_config.num_actions
    assert isinstance(empty_buffer, ReplayBuffer)
    chex.assert_shape(empty_buffer.observations, (B, T, O))
    chex.assert_shape(empty_buffer.actions, (B, T))
    chex.assert_shape(empty_buffer.rewards, (B, T))
    chex.assert_shape(empty_buffer.target_policies, (B, T, A))
    chex.assert_shape(empty_buffer.root_values, (B, T))
    chex.assert_shape(empty_buffer.last_valid_index, (B,))
    chex.assert_shape(empty_buffer.current_size, ())
    chex.assert_shape(empty_buffer.last_written_idx, ())
    assert empty_buffer.observations.dtype == FDT
    assert empty_buffer.actions.dtype == IDT
    assert empty_buffer.rewards.dtype == FDT
    assert empty_buffer.target_policies.dtype == FDT
    assert empty_buffer.root_values.dtype == FDT
    assert empty_buffer.last_valid_index.dtype == IDT
    assert empty_buffer.current_size.dtype == IDT
    assert empty_buffer.last_written_idx.dtype == IDT
    assert empty_buffer.current_size == 0
    assert empty_buffer.last_written_idx == UNVISITED
    assert jnp.all(empty_buffer.actions == UNVISITED)
    assert jnp.all(empty_buffer.rewards == 0.0)
    assert jnp.all(empty_buffer.last_valid_index == UNVISITED)
    assert empty_buffer.buffer_size == B
    assert empty_buffer.max_game_len == T

def test_add_game_single_short(empty_buffer: ReplayBuffer, dummy_game_data_fn, buffer_config: BufferConfig):
    game_len = TEST_GAME_LEN_SHORT
    game = dummy_game_data_fn(game_len=game_len, start_val=10.0)
    L = game.game_length
    updated_buffer = add_game(empty_buffer, game)
    assert updated_buffer.current_size == 1
    assert updated_buffer.last_written_idx == 0
    assert updated_buffer.last_valid_index[0] == L - 1
    assert jnp.all(updated_buffer.last_valid_index[1:] == UNVISITED)
    chex.assert_trees_all_close(updated_buffer.observations[0, :L], game.observations[:L])
    assert jnp.array_equal(updated_buffer.actions[0, :L], game.actions[:L])
    chex.assert_trees_all_close(updated_buffer.target_policies[0, :L], game.root_policies[:L])
    chex.assert_trees_all_close(updated_buffer.root_values[0, :L], game.root_values[:L])
    chex.assert_trees_all_close(updated_buffer.rewards[0, 1 : L + 1], game.rewards[1 : L + 1])
    assert updated_buffer.rewards[0, 0] == 0.0
    assert jnp.all(updated_buffer.actions[0, L:] == UNVISITED)
    if L + 1 < buffer_config.max_game_len:
        assert jnp.all(updated_buffer.rewards[0, L + 1 :] == 0.0)
    assert jnp.all(updated_buffer.observations[0, L:] == 0.0)

def test_add_game_single_full(empty_buffer: ReplayBuffer, dummy_game_data_fn):
    game = dummy_game_data_fn(game_len=TEST_MAX_GAME_LEN, start_val=20.0)
    L = game.game_length
    updated_buffer = add_game(empty_buffer, game)
    assert updated_buffer.current_size == 1
    assert updated_buffer.last_written_idx == 0
    assert updated_buffer.last_valid_index[0] == L - 1
    chex.assert_trees_all_close(updated_buffer.observations[0], game.observations)
    assert jnp.array_equal(updated_buffer.actions[0], game.actions)
    chex.assert_trees_all_close(updated_buffer.target_policies[0], game.root_policies)
    chex.assert_trees_all_close(updated_buffer.root_values[0], game.root_values)
    chex.assert_trees_all_close(updated_buffer.rewards[0, 1 : L + 1], game.rewards[1 : L + 1])

def test_add_game_multiple_and_circular(empty_buffer: ReplayBuffer, dummy_game_data_fn, buffer_config: BufferConfig):
    buffer = empty_buffer
    num_games_to_add = buffer_config.buffer_size + 2
    games_added = []
    for i in range(num_games_to_add):
        game_len = TEST_GAME_LEN_SHORT + (i % 3)
        game = dummy_game_data_fn(game_len=game_len, start_val=float(i * 10))
        games_added.append(game)
        buffer = add_game(buffer, game)

    assert buffer.current_size == buffer_config.buffer_size
    expected_last_idx = (num_games_to_add - 1) % buffer_config.buffer_size
    assert buffer.last_written_idx == expected_last_idx

    overwritten_game_0 = games_added[buffer_config.buffer_size]
    L0_scalar = overwritten_game_0.game_length.item()
    chex.assert_trees_all_close(buffer.observations[0, :L0_scalar], overwritten_game_0.observations[:L0_scalar])
    assert jnp.array_equal(buffer.actions[0, :L0_scalar], overwritten_game_0.actions[:L0_scalar])
    chex.assert_trees_all_close(buffer.rewards[0, 1 : L0_scalar + 1], overwritten_game_0.rewards[1 : L0_scalar + 1])
    assert buffer.last_valid_index[0] == L0_scalar - 1

    overwritten_game_1 = games_added[buffer_config.buffer_size + 1]
    L1_scalar = overwritten_game_1.game_length.item()
    chex.assert_trees_all_close(buffer.observations[1, :L1_scalar], overwritten_game_1.observations[:L1_scalar])
    assert jnp.array_equal(buffer.actions[1, :L1_scalar], overwritten_game_1.actions[:L1_scalar])
    chex.assert_trees_all_close(buffer.rewards[1, 1 : L1_scalar + 1], overwritten_game_1.rewards[1 : L1_scalar + 1])
    assert buffer.last_valid_index[1] == L1_scalar - 1

    original_game_2 = games_added[2]
    L2_scalar = original_game_2.game_length.item()
    chex.assert_trees_all_close(buffer.observations[2, :L2_scalar], original_game_2.observations[:L2_scalar])
    assert jnp.array_equal(buffer.actions[2, :L2_scalar], original_game_2.actions[:L2_scalar])
    chex.assert_trees_all_close(buffer.rewards[2, 1 : L2_scalar + 1], original_game_2.rewards[1 : L2_scalar + 1])
    assert buffer.last_valid_index[2] == L2_scalar - 1

@pytest.fixture
def filled_buffer(empty_buffer: ReplayBuffer, dummy_game_data_fn, buffer_config: BufferConfig) -> ReplayBuffer:
    buffer = empty_buffer
    for i in range(buffer_config.buffer_size):
        game_len = TEST_GAME_LEN_SHORT + (i % 3)
        game = dummy_game_data_fn(game_len=game_len, start_val=float(i * 10))
        buffer = add_game(buffer, game)
    assert buffer.current_size == buffer_config.buffer_size
    return buffer

@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("unroll_steps", [1, 5])
@pytest.mark.parametrize("n_step", [1, 3])
def test_sample_output_structure_and_shapes(
    filled_buffer: ReplayBuffer, initial_key: chex.PRNGKey, batch_size: int,
    unroll_steps: int, n_step: int, buffer_config: BufferConfig
):
    discount = 0.99
    O, A = buffer_config.obs_dim, buffer_config.num_actions
    K = unroll_steps
    batch_size = min(batch_size, filled_buffer.current_size)
    if batch_size == 0: pytest.skip("Buffer is empty")

    sampled_batch, _ = sample(
        filled_buffer, initial_key, batch_size, unroll_steps, n_step, discount
    )

    assert isinstance(sampled_batch, TrainingBatch)
    chex.assert_shape(sampled_batch.observations_traj, (batch_size, K + 1, O))
    chex.assert_shape(sampled_batch.actions_traj, (batch_size, K))
    chex.assert_shape(sampled_batch.target_policies_traj, (batch_size, K, A))
    chex.assert_shape(sampled_batch.target_rewards_traj, (batch_size, K))
    chex.assert_shape(sampled_batch.target_values_traj, (batch_size, K))
    chex.assert_shape(sampled_batch.valid_mask, (batch_size, K))
    assert sampled_batch.observations_traj.dtype == FDT
    assert sampled_batch.actions_traj.dtype == IDT
    assert sampled_batch.target_policies_traj.dtype == FDT
    assert sampled_batch.target_rewards_traj.dtype == FDT
    assert sampled_batch.target_values_traj.dtype == FDT
    assert sampled_batch.valid_mask.dtype == jnp.bool_

# Helper (keep as is)
def _gather_single_trajectory_test_wrapper(
    game_idx, start_time, game_length,
    all_obs, all_act, all_rew, all_pol, all_val,
    K, N, discount):
    from ReplayBuffer import _gather_single_trajectory
    return _gather_single_trajectory(
        game_idx=game_idx, start_time=start_time, game_length=game_length,
        all_obs=all_obs, all_act=all_act, all_rew=all_rew, all_pol=all_pol, all_val=all_val,
        K=K, N=N, discount=discount
    )

@pytest.mark.parametrize("unroll_steps", [5])
@pytest.mark.parametrize("n_step", [3])
def test_sample_masking_near_game_end(
    empty_buffer: ReplayBuffer, dummy_game_data_fn, initial_key: chex.PRNGKey,
    unroll_steps: int, n_step: int, buffer_config: BufferConfig # Added buffer_config
):
    discount = 0.99
    batch_size = 1
    game_len = TEST_GAME_LEN_SHORT
    game = dummy_game_data_fn(game_len=game_len, start_val=100.0)
    buffer = add_game(empty_buffer, game)
    game_indices = jnp.array([0], dtype=IDT)
    start_times = jnp.array([3], dtype=IDT)
    game_lengths = jnp.array([game_len], dtype=IDT)

    vectorized_gather = jax.vmap(
        partial(
            _gather_single_trajectory_test_wrapper,
            K=unroll_steps, N=n_step, discount=discount
        ),
        in_axes=(0, 0, 0, None, None, None, None, None),
        out_axes=0
    )
    (
        obs_traj, act_traj, rew_traj, pol_traj, val_traj, valid_mask
    ) = vectorized_gather(
        game_indices, start_times, game_lengths, buffer.observations,
        buffer.actions, buffer.rewards, buffer.target_policies, buffer.root_values
    )

    expected_mask = jnp.array([[True, True, True, False, False]], dtype=jnp.bool_)
    chex.assert_trees_all_close(valid_mask, expected_mask)
    assert act_traj[0, 3] == UNVISITED
    assert act_traj[0, 4] == UNVISITED
    assert rew_traj[0, 3] == 0.0
    assert rew_traj[0, 4] == 0.0
    assert jnp.all(pol_traj[0, 3] == 0.0)
    assert jnp.all(pol_traj[0, 4] == 0.0)
    assert val_traj[0, 3] == 0.0
    assert val_traj[0, 4] == 0.0
    # Corrected Action Check: Sampled action k=0 is a_{t+1} = a_4, stored at index 4
    assert act_traj[0, 0] == game.actions[3 + 0 + 1] # Check action a_4
    assert act_traj[0, 1] == game.actions[3 + 1 + 1] # Check action a_5
    # Corrected Reward Check: Sampled reward k=0 is r_{t+1} = r_4, stored at index 4
    assert rew_traj[0, 0] == game.rewards[3 + 0 + 1] # Check reward r_4
    assert rew_traj[0, 1] == game.rewards[3 + 1 + 1] # Check reward r_5

def test_sample_jit_compilation(filled_buffer: ReplayBuffer, initial_key: chex.PRNGKey):
    batch_size = 2
    unroll_steps = 3
    n_step = 2
    discount = 0.99
    jitted_sample = jax.jit(
        partial(sample, batch_size=batch_size, unroll_steps=unroll_steps, n_step=n_step, discount=discount),
    )
    sampled_batch1, key = jitted_sample(filled_buffer, initial_key)
    sampled_batch2, _ = jitted_sample(filled_buffer, key)
    assert isinstance(sampled_batch1, TrainingBatch)
    assert isinstance(sampled_batch2, TrainingBatch)
    assert sampled_batch1.observations_traj is not None
    assert sampled_batch2.observations_traj is not None

def test_sample_circular_buffer_coverage(
    empty_buffer: ReplayBuffer, dummy_game_data_fn, initial_key: chex.PRNGKey,
    buffer_config: BufferConfig
):
    buffer = empty_buffer
    B = buffer_config.buffer_size
    num_overwrite = 2
    num_total_games = B + num_overwrite
    games_added_data = {}
    for i in range(num_total_games):
        game_len = TEST_GAME_LEN_SHORT + (i % 2)
        game_start_val = float(i * 100)
        game = dummy_game_data_fn(game_len=game_len, start_val=game_start_val)
        buffer = add_game(buffer, game)
        games_added_data[buffer.last_written_idx.item()] = game_start_val

    assert buffer.current_size == B
    assert buffer.last_written_idx == (num_total_games - 1) % B
    expected_vals_at_indices = { 0: 500.0, 1: 600.0, 2: 200.0, 3: 300.0, 4: 400.0 }
    for idx, val in expected_vals_at_indices.items():
         assert games_added_data[idx] == val

    num_samples = B * 20
    batch_size = 4
    unroll_steps = 2
    n_step = 1
    discount = 0.99
    key = initial_key
    jitted_sample = jax.jit(
        partial(sample, batch_size=batch_size, unroll_steps=unroll_steps, n_step=n_step, discount=discount),
    )

    sampled_game_identifiers = []
    num_batches = num_samples // batch_size
    for _ in range(num_batches):
        batch, key = jitted_sample(buffer, key)
        first_obs_values = batch.observations_traj[:, 0, 0]
        inferred_identifiers = (jnp.floor(first_obs_values / 100.0) * 100.0).astype(FDT)
        sampled_game_identifiers.extend(inferred_identifiers.tolist())

    counts = collections.Counter(sampled_game_identifiers)
    print("\nSampled Game Identifier Counts (Expected ~Uniform):")
    print(counts)
    valid_start_values = set(expected_vals_at_indices.values())
    sampled_identifier_set = set(counts.keys())
    assert sampled_identifier_set == valid_start_values, \
        f"Sampled identifiers {sampled_identifier_set} don't match valid game values {valid_start_values}"
    assert len(counts) == B, f"Expected to sample {B} unique games, but got {len(counts)}"

def test_add_game_stores_final_reward_correctly(empty_buffer: ReplayBuffer, buffer_config: BufferConfig):
    game_len = 5
    final_reward_val = jnp.array(1.0, dtype=FDT)
    rew_padded = jnp.zeros((buffer_config.max_game_len,), dtype=FDT)
    rew_padded = rew_padded.at[game_len].set(final_reward_val)
    obs_pad = jnp.zeros((buffer_config.max_game_len, buffer_config.obs_dim), dtype=FDT)
    act_pad = jnp.full((buffer_config.max_game_len,), UNVISITED, dtype=IDT)
    pol_pad = jnp.zeros((buffer_config.max_game_len, buffer_config.num_actions), dtype=FDT)
    val_pad = jnp.zeros((buffer_config.max_game_len,), dtype=FDT)
    obs_pad = obs_pad.at[:game_len].set(jnp.arange(game_len)[:, None] * 0.1)
    act_pad = act_pad.at[:game_len].set(jnp.arange(game_len) % buffer_config.num_actions)
    game_input_to_add = GameData(
        observations=obs_pad, actions=act_pad, rewards=rew_padded,
        root_policies=pol_pad, root_values=val_pad,
        game_length=jnp.array(game_len, dtype=IDT)
    )
    updated_buffer = add_game(empty_buffer, game_input_to_add)
    assert updated_buffer.current_size == 1
    assert updated_buffer.last_written_idx == 0
    assert updated_buffer.last_valid_index[0] == game_len - 1
    stored_reward_array = updated_buffer.rewards[0]
    print(f"\nDEBUG: Stored reward array in buffer at index 0 (first {game_len+2} elements):")
    print(stored_reward_array[:game_len+2])
    assert stored_reward_array[game_len].item() == final_reward_val.item(), \
        f"Final reward {final_reward_val.item()} not found at index {game_len}. Found {stored_reward_array[game_len].item()}"
    assert jnp.all(stored_reward_array[:game_len] == 0.0)
    if game_len + 1 < buffer_config.max_game_len:
         assert jnp.all(stored_reward_array[game_len+1:] == 0.0)

@pytest.mark.parametrize("start_time_offset_from_end", [1, 3])
@pytest.mark.parametrize("unroll_steps", [4])
@pytest.mark.parametrize("n_step", [3])
def test_sample_n_step_target_value_end_game(
    empty_buffer: ReplayBuffer, dummy_game_data_fn, initial_key: chex.PRNGKey,
    start_time_offset_from_end: int, unroll_steps: int, n_step: int,
    buffer_config: BufferConfig
):
    discount = 0.9
    batch_size = 1
    game_len = TEST_GAME_LEN_SHORT
    start_val = 300.0
    final_reward = 20.0
    game = dummy_game_data_fn(game_len=game_len, start_val=start_val)
    game = game.replace(rewards=game.rewards.at[game_len].set(final_reward))
    buffer = add_game(empty_buffer, game)
    key = initial_key
    start_time = game_len - start_time_offset_from_end
    start_time = max(0, start_time)
    start_time = min(start_time, game_len - 1) if game_len > 0 else 0
    K = unroll_steps
    N = n_step
    jitted_sample = jax.jit(
        partial(sample, batch_size=batch_size, unroll_steps=unroll_steps, n_step=n_step, discount=discount),
    )
    sampled_batch, _ = jitted_sample(buffer, key)

    print("\n--- Manual N-Step Calculation ---")
    expected_target_values = []
    for k in range(K):
        current_time_base = start_time + k
        print(f"\nCalculating target z_{k} (for state s_{current_time_base})")

        if current_time_base >= game_len:
            print(f"  State s_{current_time_base} is invalid (>= game_len={game_len}). Target = 0.0")
            expected_target_values.append(0.0)
            continue

        current_reward_sum = 0.0
        print(f"  N-step rewards (indices {current_time_base + 1} to {current_time_base + N}):")
        for i in range(N):
            reward_idx = current_time_base + 1 + i
            reward = 0.0
            is_reward_valid = reward_idx <= game_len and reward_idx < buffer_config.max_game_len
            if is_reward_valid:
                 reward = game.rewards[reward_idx].item()
            print(f"    i={i}, reward_idx={reward_idx}, valid={is_reward_valid}, reward={reward:.2f}, discounted={(discount**i) * reward:.3f}")
            current_reward_sum += (discount**i) * reward
        print(f"  Calculated reward_sum = {current_reward_sum:.3f}")

        bootstrap_idx = current_time_base + N
        bootstrap_val = 0.0
        is_bootstrap_valid = bootstrap_idx < game_len and bootstrap_idx < buffer_config.max_game_len
        if is_bootstrap_valid:
            bootstrap_val = game.root_values[bootstrap_idx].item()
        print(f"  Bootstrap value: idx={bootstrap_idx}, valid={is_bootstrap_valid}, value={bootstrap_val:.3f}")

        expected_z_k = current_reward_sum + (discount**N) * bootstrap_val
        print(f"  Final target z_{k} = {current_reward_sum:.3f} + ({discount:.2f}^{N}) * {bootstrap_val:.3f} = {expected_z_k:.3f}")
        expected_target_values.append(expected_z_k)

    expected_target_values_jnp = jnp.array(expected_target_values, dtype=FDT)
    print("\n--- Comparison ---")
    print("Manual Expected:", expected_target_values_jnp)
    print("Sampled Actual :", sampled_batch.target_values_traj[0])

# --- Add this test to test_replay_buffer.py ---
# Ensure necessary imports: pytest, jax, jnp, chex, partial, BufferConfig, GameData, add_game, sample, UNVISITED, FDT, IDT

def test_sample_n_step_target_perspective(
    empty_buffer: ReplayBuffer,
    initial_key: chex.PRNGKey,
    buffer_config: BufferConfig # Use the standard buffer config fixture
):
    """
    Tests if N-step targets reflect the correct player perspective
    for a known winning terminal reward.
    """
    # --- Setup ---
    game_len = 5 # Steps 0, 1, 2, 3, 4. Player X moves at 0, 2, 4. Player O moves at 1, 3.
    N = 3        # N-step return
    K = 5        # Unroll steps (sample steps t=0..4 -> targets z0..z4)
    discount = 1.0 # Use discount=1 for simplicity in manual calc
    batch_size = 1
    final_reward = jnp.array(1.0, dtype=FDT) # Player X (at step 4) wins

    # Create GameData with specific rewards and values reflecting the end state
    # Rewards: Only r_5 = +1.0 (at index 5)
    rew_padded = jnp.zeros((buffer_config.max_game_len,), dtype=FDT)
    rew_padded = rew_padded.at[game_len].set(final_reward)

    # Values: Let's assume perfect MCTS values were stored
    # v_4 (X's turn, leads to win) = +1.0
    # v_3 (O's turn, leads to loss) = -1.0
    # v_2 (X's turn, leads to win) = +1.0
    # v_1 (O's turn, leads to loss) = -1.0
    # v_0 (X's turn, leads to win) = +1.0
    val_ingame = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=FDT)
    val_pad = jnp.zeros((buffer_config.max_game_len,), dtype=FDT).at[:game_len].set(val_ingame)

    # Other dummy data (content doesn't matter much for this test)
    obs_pad = jnp.zeros((buffer_config.max_game_len, buffer_config.obs_dim), dtype=FDT)
    act_pad = jnp.full((buffer_config.max_game_len,), 0, dtype=IDT) # Use action 0
    pol_pad = jnp.zeros((buffer_config.max_game_len, buffer_config.num_actions), dtype=FDT)
    game_input_to_add = GameData(
        observations=obs_pad, actions=act_pad, rewards=rew_padded,
        root_policies=pol_pad, root_values=val_pad,
        game_length=jnp.array(game_len, dtype=IDT)
    )
    buffer = add_game(empty_buffer, game_input_to_add)

    # --- Manually Calculate Expected Targets (with N-parity bootstrap flip) ---
    # N=3 is odd, so bootstrap value sign should be flipped.
    expected_targets = []
    for k in range(K): # Calculate z_k for k=0..4 (states s_0..s_4)
        current_time_base = k # Start time t=0
        reward_sum = 0.0
        # Sum rewards r_{k+1} to r_{k+N}
        for i in range(N):
            reward_idx = current_time_base + 1 + i
            reward = 0.0
            if reward_idx <= game_len and reward_idx < buffer_config.max_game_len:
                reward = game_input_to_add.rewards[reward_idx].item()
            reward_sum += (discount**i) * reward

        # Bootstrap value v_{k+N}
        bootstrap_idx = current_time_base + N
        bootstrap_val = 0.0
        if bootstrap_idx < game_len and bootstrap_idx < buffer_config.max_game_len:
            bootstrap_val = game_input_to_add.root_values[bootstrap_idx].item()

        # Apply N-parity flip (N=3 is odd -> flip)
        adjusted_bootstrap_val = -bootstrap_val # Flip sign

        z_k = reward_sum + (discount**N) * adjusted_bootstrap_val
        expected_targets.append(z_k)

    expected_targets_jnp = jnp.array(expected_targets, dtype=FDT)
    print(f"\nDEBUG (N={N}, L={game_len}): Manually Expected Targets (z_0..z_{K-1}) = {expected_targets_jnp}")

    # --- Sample using. -1. the function under test ---
    # Use the potentially *unfixed* sample/gather function for this test
    """jitted_sample = jax.jit(
        partial(sample, batch_size=batch_size, unroll_steps=unroll_steps, n_step=n_step, discount=discount),
        static_argnames=("batch_size", "unroll_steps", "n_step", "discount") # Ensure sample uses correct N/K
    )"""

    # Use a key that ensures we sample game 0 at start_time 0
    # This requires modifying sample or using _gather_single_trajectory directly
    # Simpler: Assume sample picks game 0, start_time 0 (or run many times)
    # For robustness, let's call _gather_single_trajectory directly
    from ReplayBuffer import _gather_single_trajectory # Import helper

    sampled_output = _gather_single_trajectory(
        game_idx=jnp.array(0, dtype=IDT),
        start_time=jnp.array(0, dtype=IDT),
        game_length=jnp.array(game_len, dtype=IDT),
        all_obs=buffer.observations,
        all_act=buffer.actions,
        all_rew=buffer.rewards,
        all_pol=buffer.target_policies,
        all_val=buffer.root_values,
        K=K, N=N, discount=discount
    )
    # Extract the sampled targets (index 4 in the tuple)
    sampled_targets_jnp = sampled_output[4]
    print(f"DEBUG (N={N}, L={game_len}): Sampled Targets (z_0..z_{K-1}) = {sampled_targets_jnp}")


    # --- Assert ---
    # Check if the sampled targets match the manually calculated ones (with flip)
    chex.assert_trees_all_close(sampled_targets_jnp, expected_targets_jnp, atol=1e-5)


def test_sample_retrieves_terminal_action(
    empty_buffer: ReplayBuffer,
    buffer_config: BufferConfig,
    initial_key: chex.PRNGKey
):
    """
    Tests if sample correctly retrieves the action taken from the last non-terminal state.
    """
    buffer = empty_buffer
    T = buffer_config.max_game_len
    O = buffer_config.obs_dim
    A = buffer_config.num_actions

    # --- 1. Create GameData with a known terminal action ---
    game_len = 4 # States s0, s1, s2, s3. Last state is s3. Terminal action taken from s3.
    terminal_action = jnp.array(A - 1, dtype=IDT) # Use last possible action as terminal action

    # Create dummy data, ensuring action at index L=game_len is set
    obs_np = jnp.arange(T * O, dtype=FDT).reshape(T, O) * 0.1
    # Actions: 0, 1, 2, terminal_action, -1, ...
    act_np = jnp.full((T,), UNVISITED, dtype=IDT)
    for i in range(game_len):
        act_np = act_np.at[i].set(jnp.array(i % A, dtype=IDT))
    act_np = act_np.at[game_len].set(terminal_action) # <<< SET TERMINAL ACTION a_L

    rew_np = jnp.zeros((T,), dtype=FDT)
    rew_np = rew_np.at[game_len].set(1.0) # Reward r_L received entering terminal state (optional for this test)
    pol_np = jnp.zeros((T, A), dtype=FDT)
    val_np = jnp.zeros((T,), dtype=FDT)

    known_game_data = GameData(
        observations=jnp.asarray(obs_np),
        actions=jnp.asarray(act_np),
        rewards=jnp.asarray(rew_np),
        root_policies=jnp.asarray(pol_np),
        root_values=jnp.asarray(val_np),
        game_length=jnp.array(game_len, dtype=IDT)
    )
    print(f"\n--- Known Game Data ---")
    print(f"Game Length (L): {known_game_data.game_length.item()}")
    print(f"Actions Stored (Indices 0 to L+1): {known_game_data.actions[:game_len+2]}")
    chex.assert_equal(known_game_data.actions[game_len], terminal_action)

    # --- 2. Add to Buffer ---
    buffer = add_game(buffer, known_game_data)
    assert buffer.current_size == 1
    # Verify storage (optional sanity check)
    assert buffer.actions[0, game_len].item() == terminal_action.item()
    assert buffer.last_valid_index[0].item() == game_len - 1

    # --- 3. Sample a segment ending at the last valid state ---
    batch_size = 1
    unroll_steps = game_len # K = L -> Sample steps k=0..L-1
    n_step = 1
    discount = 1.0
    key = initial_key

    # We need start_time t=0 to get the full relevant segment
    # To force this, we can call _gather_single_trajectory directly, or sample
    # multiple times hoping to get t=0 (less reliable). Let's call helper.

    key, gather_key = jax.random.split(key) # Not really used by helper
    (
        obs_traj, act_traj, rew_traj, pol_traj, target_val_traj, valid_mask
    ) = ReplayBuffer._gather_single_trajectory(
        game_idx=jnp.array(0, dtype=IDT),       # Only one game in buffer
        start_time=jnp.array(0, dtype=IDT),     # Start at the beginning
        game_length=known_game_data.game_length,# L=4
        all_obs=buffer.observations,
        all_act=buffer.actions,
        all_rew=buffer.rewards,
        all_pol=buffer.target_policies,
        all_val=buffer.root_values,
        K=unroll_steps,                         # K=4, so we sample actions a1..a4
        N=n_step,                               # N=1
        discount=discount                       # 1.0
    )

    # --- 4. Assert Action ---
    # act_traj contains [a1, a2, a3, a4] (indices k=0, 1, 2, 3)
    # a4 is the terminal action, taken from state s3 (last valid state)
    # It corresponds to k = L - 1 = 4 - 1 = 3 within act_traj
    terminal_action_index_in_traj = game_len - 1

    print(f"\n--- Sampled Trajectory ---")
    print(f"Sampled Actions (a_{{t+1}}..a_{{t+K}}): {act_traj}") # K=L=4 -> a1, a2, a3, a4
    print(f"Valid Mask: {valid_mask}") # Should be [T, T, T, T]

    # Check the action corresponding to the last valid state transition
    retrieved_terminal_action = act_traj[terminal_action_index_in_traj]

    print(f"Expected Terminal Action (a_L): {terminal_action.item()}")
    print(f"Retrieved Action at index k=L-1 ({terminal_action_index_in_traj}): {retrieved_terminal_action.item()}")

    assert retrieved_terminal_action == terminal_action, \
        f"Sampled action for last step ({retrieved_terminal_action}) doesn't match stored terminal action ({terminal_action})."

    # Also check that the mask for this step is True
    assert valid_mask[terminal_action_index_in_traj], \
        f"Valid mask for the terminal action step (k={terminal_action_index_in_traj}) should be True."