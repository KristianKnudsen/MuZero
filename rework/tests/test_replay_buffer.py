# --- START OF FILE test_replay_buffer.py ---

import pytest
import jax
import jax.numpy as jnp
import chex
import collections
from functools import partial

# Assume config.py and ReplayBuffer.py are importable
from config import * # IDT, FDT, UNVISITED, BufferConfig
from ReplayBuffer import (
    create_replay_buffer,
    add_game,
    sample,
    ReplayBuffer,
    GameData,
    TrainingBatch
)

# --- Constants for Testing ---
TEST_BUFFER_SIZE = 5
TEST_MAX_GAME_LEN = 10
TEST_OBS_DIM = 8
TEST_NUM_ACTIONS = 4
TEST_GAME_LEN_SHORT = 6 # A game shorter than max_game_len
TEST_GAME_LEN_FULL = TEST_MAX_GAME_LEN # A game exactly max_game_len

# --- Fixtures ---

@pytest.fixture
def buffer_config() -> BufferConfig:
    """Provides the replay buffer configuration."""
    return BufferConfig(
        buffer_size=TEST_BUFFER_SIZE,
        max_game_len=TEST_MAX_GAME_LEN,
        obs_dim=TEST_OBS_DIM,
        num_actions=TEST_NUM_ACTIONS
    )

@pytest.fixture
def initial_key() -> chex.PRNGKey:
    """Provides a deterministic JAX PRNG key."""
    return jax.random.PRNGKey(0)

@pytest.fixture
def empty_buffer(buffer_config: BufferConfig) -> ReplayBuffer:
    """Provides an empty replay buffer."""
    return create_replay_buffer(buffer_config)

@pytest.fixture
def dummy_game_data_fn():
    """Provides a function to create dummy game data."""
    def _create_game(game_len: int, start_val: float = 0.0) -> GameData:
        """Creates a dummy game trajectory."""
        game_len = min(game_len, TEST_MAX_GAME_LEN) # Ensure it doesn't exceed max
        steps = jnp.arange(game_len)
        # Simple sequential data for easy checking
        obs = jnp.stack([jnp.full((TEST_OBS_DIM,), start_val + i, dtype=FDT) for i in steps], axis=0)
        act = (steps % TEST_NUM_ACTIONS).astype(IDT)
        # Reward received *after* action[t-1] to reach state obs[t]
        rew = (steps * 0.1 + start_val * 0.1).astype(FDT)
        pol = jax.nn.softmax(jnp.stack([jnp.arange(TEST_NUM_ACTIONS) + i for i in steps], axis=0).astype(FDT), axis=-1)
        val = (steps * 0.05 + start_val * 0.05).astype(FDT)
        return GameData(
            observations=obs,
            actions=act,
            rewards=rew,
            root_policies=pol,
            root_values=val,
            game_length=jnp.array(game_len, dtype=IDT)
        )
    return _create_game

# --- Test Cases ---

# === Test Creation ===
def test_create_replay_buffer_structure_and_types(empty_buffer: ReplayBuffer, buffer_config: BufferConfig):
    """Tests the structure, shapes, and dtypes of a newly created buffer."""
    B, T, O, A = buffer_config.buffer_size, buffer_config.max_game_len, buffer_config.obs_dim, buffer_config.num_actions

    assert isinstance(empty_buffer, ReplayBuffer)
    # Check shapes
    chex.assert_shape(empty_buffer.observations, (B, T, O))
    chex.assert_shape(empty_buffer.actions, (B, T))
    chex.assert_shape(empty_buffer.rewards, (B, T))
    chex.assert_shape(empty_buffer.target_policies, (B, T, A))
    chex.assert_shape(empty_buffer.root_values, (B, T))
    chex.assert_shape(empty_buffer.last_valid_index, (B,))
    chex.assert_shape(empty_buffer.current_size, ())
    chex.assert_shape(empty_buffer.last_written_idx, ())

    # Check dtypes
    assert empty_buffer.observations.dtype == FDT
    assert empty_buffer.actions.dtype == IDT
    assert empty_buffer.rewards.dtype == FDT
    assert empty_buffer.target_policies.dtype == FDT
    assert empty_buffer.root_values.dtype == FDT
    assert empty_buffer.last_valid_index.dtype == IDT
    assert empty_buffer.current_size.dtype == IDT
    assert empty_buffer.last_written_idx.dtype == IDT

    # Check initial scalar values
    assert empty_buffer.current_size == 0
    assert empty_buffer.last_written_idx == UNVISITED # -1

    # Check initial fill values (sample one)
    assert jnp.all(empty_buffer.actions == UNVISITED)
    assert jnp.all(empty_buffer.rewards == 0.0)
    assert jnp.all(empty_buffer.last_valid_index == UNVISITED)

    # Check config storage
    assert empty_buffer.buffer_size == B
    assert empty_buffer.max_game_len == T

# === Test add_game ===
def test_add_game_single_short(empty_buffer: ReplayBuffer, dummy_game_data_fn):
    """Tests adding a single short game to an empty buffer."""
    game = dummy_game_data_fn(game_len=TEST_GAME_LEN_SHORT, start_val=10.0)
    L = game.game_length

    updated_buffer = add_game(empty_buffer, game)

    # Check metadata
    assert updated_buffer.current_size == 1
    assert updated_buffer.last_written_idx == 0
    assert updated_buffer.last_valid_index[0] == L - 1
    # Check other last_valid_index remain UNVISITED
    assert jnp.all(updated_buffer.last_valid_index[1:] == UNVISITED)

    # Check data was copied correctly (first L steps)
    chex.assert_trees_all_close(updated_buffer.observations[0, :L], game.observations)
    assert jnp.array_equal(updated_buffer.actions[0, :L], game.actions)
    chex.assert_trees_all_close(updated_buffer.rewards[0, :L], game.rewards)
    chex.assert_trees_all_close(updated_buffer.target_policies[0, :L], game.root_policies)
    chex.assert_trees_all_close(updated_buffer.root_values[0, :L], game.root_values)

    # Check padding (steps L to T-1)
    assert jnp.all(updated_buffer.actions[0, L:] == UNVISITED)
    assert jnp.all(updated_buffer.rewards[0, L:] == 0.0)
    # Check a padded observation value
    assert jnp.all(updated_buffer.observations[0, L:] == 0.0)

def test_add_game_single_full(empty_buffer: ReplayBuffer, dummy_game_data_fn):
    """Tests adding a single game of maximum length."""
    game = dummy_game_data_fn(game_len=TEST_MAX_GAME_LEN, start_val=20.0)
    L = game.game_length

    updated_buffer = add_game(empty_buffer, game)

    assert updated_buffer.current_size == 1
    assert updated_buffer.last_written_idx == 0
    assert updated_buffer.last_valid_index[0] == L - 1

    # Check data was copied correctly (all T steps)
    chex.assert_trees_all_close(updated_buffer.observations[0], game.observations)
    assert jnp.array_equal(updated_buffer.actions[0], game.actions)
    # ... check others ...

def test_add_game_multiple_and_circular(empty_buffer: ReplayBuffer, dummy_game_data_fn, buffer_config: BufferConfig):
    """Tests filling the buffer and the circular overwrite mechanism."""
    buffer = empty_buffer
    num_games_to_add = buffer_config.buffer_size + 2 # Fill and overwrite 2

    games_added = []
    for i in range(num_games_to_add):
        # Use varying lengths and start values for distinction
        game_len = TEST_GAME_LEN_SHORT + (i % 3)
        game = dummy_game_data_fn(game_len=game_len, start_val=float(i * 10))
        games_added.append(game)
        buffer = add_game(buffer, game)

    # Check metadata after filling and overwriting
    assert buffer.current_size == buffer_config.buffer_size
    # Last write should be at index 1 (0 -> 1 -> 2 -> 3 -> 4 -> 0 -> 1)
    expected_last_idx = (num_games_to_add - 1) % buffer_config.buffer_size
    assert buffer.last_written_idx == expected_last_idx # Should be 1

    # Check that the first two games (indices 0, 1) were overwritten
    # Index 0 should contain game B (index 5 in games_added)
    overwritten_game_0 = games_added[buffer_config.buffer_size] # 6th game added (index 5)
    L0 = overwritten_game_0.game_length
    chex.assert_trees_all_close(buffer.observations[0, :L0, 0], overwritten_game_0.observations[:, 0]) # Check first obs feature
    assert buffer.last_valid_index[0] == L0 - 1

    # Index 1 should contain game B+1 (index 6 in games_added) - the last game added
    overwritten_game_1 = games_added[buffer_config.buffer_size + 1] # 7th game added (index 6)
    L1 = overwritten_game_1.game_length
    chex.assert_trees_all_close(buffer.observations[1, :L1, 0], overwritten_game_1.observations[:, 0])
    assert buffer.last_valid_index[1] == L1 - 1

    # Index 2 should still contain the 3rd game added (index 2)
    original_game_2 = games_added[2]
    L2 = original_game_2.game_length
    chex.assert_trees_all_close(buffer.observations[2, :L2, 0], original_game_2.observations[:, 0])
    assert buffer.last_valid_index[2] == L2 - 1


# === Test sample ===

@pytest.fixture
def filled_buffer(empty_buffer: ReplayBuffer, dummy_game_data_fn, buffer_config: BufferConfig) -> ReplayBuffer:
    """Provides a buffer filled with games of varying lengths."""
    buffer = empty_buffer
    for i in range(buffer_config.buffer_size):
        game_len = TEST_GAME_LEN_SHORT + (i % 3) # Vary lengths (6, 7, 8, 6, 7)
        game = dummy_game_data_fn(game_len=game_len, start_val=float(i * 10))
        buffer = add_game(buffer, game)
    assert buffer.current_size == buffer_config.buffer_size
    return buffer

@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("unroll_steps", [1, 5]) # K
@pytest.mark.parametrize("n_step", [1, 3])      # N
def test_sample_output_structure_and_shapes(
    filled_buffer: ReplayBuffer,
    initial_key: chex.PRNGKey,
    batch_size: int,
    unroll_steps: int,
    n_step: int,
    buffer_config: BufferConfig
):
    """Tests the output structure and shapes of the sample function."""
    discount = 0.99
    O, A = buffer_config.obs_dim, buffer_config.num_actions
    K = unroll_steps

    # Ensure batch size isn't larger than buffer size for this test
    batch_size = min(batch_size, filled_buffer.current_size)
    if batch_size == 0: pytest.skip("Buffer is empty")


    sampled_batch, _ = sample(
        filled_buffer, initial_key, batch_size, unroll_steps, n_step, discount
    )

    assert isinstance(sampled_batch, TrainingBatch)
    # Check shapes
    chex.assert_shape(sampled_batch.observations_traj, (batch_size, K + 1, O))
    chex.assert_shape(sampled_batch.actions_traj, (batch_size, K))
    chex.assert_shape(sampled_batch.target_policies_traj, (batch_size, K, A))
    chex.assert_shape(sampled_batch.target_rewards_traj, (batch_size, K))
    chex.assert_shape(sampled_batch.target_values_traj, (batch_size, K))
    chex.assert_shape(sampled_batch.valid_mask, (batch_size, K))

    # Check dtypes
    assert sampled_batch.observations_traj.dtype == FDT
    assert sampled_batch.actions_traj.dtype == IDT
    assert sampled_batch.target_policies_traj.dtype == FDT
    assert sampled_batch.target_rewards_traj.dtype == FDT
    assert sampled_batch.target_values_traj.dtype == FDT
    assert sampled_batch.valid_mask.dtype == jnp.bool_

@pytest.mark.parametrize("unroll_steps", [5])
@pytest.mark.parametrize("n_step", [3])
def test_sample_masking_near_game_end(
    empty_buffer: ReplayBuffer, # Start empty for precise control
    dummy_game_data_fn,
    initial_key: chex.PRNGKey,
    unroll_steps: int,
    n_step: int,
):
    """Tests that the valid_mask is correct when sampling near game end."""
    discount = 0.99
    batch_size = 1

    # Add one short game
    game_len = TEST_GAME_LEN_SHORT # 6 steps (indices 0 to 5)
    game = dummy_game_data_fn(game_len=game_len, start_val=100.0)
    buffer = add_game(empty_buffer, game)

    # Force sampling the only game (index 0) and a specific start time
    # Sample start_time = 3. Indices needed for K=5 steps:
    # Obs: 3, 4, 5, 6, 7, 8
    # Act/Rew: 4, 5, 6, 7, 8
    # Pol/Val/Mask: 3, 4, 5, 6, 7
    # Valid game indices are 0, 1, 2, 3, 4, 5 (length 6)
    game_indices = jnp.array([0], dtype=IDT)
    start_times = jnp.array([3], dtype=IDT)
    game_lengths = jnp.array([game_len], dtype=IDT)

    # Manually call the vmapped helper function for direct testing
    vectorized_gather = jax.vmap(
        partial(
            _gather_single_trajectory_test_wrapper, # Use wrapper below
            K=unroll_steps, N=n_step, discount=discount
        ),
        in_axes=(0, 0, 0, None, None, None, None, None), # Map over indices and start times
        out_axes=0
    )

    # Call the vmapped function
    (
        obs_traj, act_traj, rew_traj, pol_traj, val_traj, valid_mask
    ) = vectorized_gather(
        game_indices,
        start_times,
        game_lengths,
        buffer.observations,
        buffer.actions,
        buffer.rewards,
        buffer.target_policies,
        buffer.root_values
    )

    # Expected mask for K=5, start_time=3, game_len=6:
    # Indices: 3, 4, 5, 6, 7
    # Valid? : T, T, T, F, F (indices 3, 4, 5 are < game_len=6)
    expected_mask = jnp.array([[True, True, True, False, False]], dtype=jnp.bool_)
    chex.assert_trees_all_close(valid_mask, expected_mask)

    # Check padding/masking on outputs for invalid steps (k=3, 4)
    # Actions should be UNVISITED
    assert act_traj[0, 3] == UNVISITED
    assert act_traj[0, 4] == UNVISITED
    # Rewards should be 0.0
    assert rew_traj[0, 3] == 0.0
    assert rew_traj[0, 4] == 0.0
    # Policies should be 0.0
    assert jnp.all(pol_traj[0, 3] == 0.0)
    assert jnp.all(pol_traj[0, 4] == 0.0)
     # Target values should be 0.0
    assert val_traj[0, 3] == 0.0
    assert val_traj[0, 4] == 0.0

    # Check valid steps (k=0, 1, 2) have correct non-padded data
    # Action at k=0 corresponds to game action at t=4
    assert act_traj[0, 0] == game.actions[4] # start_time(3) + k(0) + 1 = 4
    assert act_traj[0, 1] == game.actions[5] # start_time(3) + k(1) + 1 = 5
    # Reward at k=0 corresponds to game reward at t=4
    assert rew_traj[0, 0] == game.rewards[4]
    assert rew_traj[0, 1] == game.rewards[5]


# Helper function to call _gather_single_trajectory with keyword args for testing vmap
def _gather_single_trajectory_test_wrapper(
    game_idx, start_time, game_length,
    all_obs, all_act, all_rew, all_pol, all_val,
    K, N, discount):
    # Import needs to be inside if function is defined locally
    from ReplayBuffer import _gather_single_trajectory
    return _gather_single_trajectory(
        game_idx=game_idx, start_time=start_time, game_length=game_length,
        all_obs=all_obs, all_act=all_act, all_rew=all_rew, all_pol=all_pol, all_val=all_val,
        K=K, N=N, discount=discount
    )


def test_sample_jit_compilation(filled_buffer: ReplayBuffer, initial_key: chex.PRNGKey):
    """Checks if the sample function is JIT compilable."""
    batch_size = 2
    unroll_steps = 3
    n_step = 2
    discount = 0.99

    jitted_sample = jax.jit(
        partial(sample, batch_size=batch_size, unroll_steps=unroll_steps, n_step=n_step, discount=discount),
    )

    # Call twice: once to compile, once to check execution
    sampled_batch1, key = jitted_sample(filled_buffer, initial_key)
    sampled_batch2, _ = jitted_sample(filled_buffer, key)

    assert isinstance(sampled_batch1, TrainingBatch)
    assert isinstance(sampled_batch2, TrainingBatch)
    # Simple check that output exists
    assert sampled_batch1.observations_traj is not None
    assert sampled_batch2.observations_traj is not None

def test_sample_circular_buffer_coverage(
    empty_buffer: ReplayBuffer,
    dummy_game_data_fn,
    initial_key: chex.PRNGKey,
    buffer_config: BufferConfig
):
    """
    Tests if sampling correctly covers all valid games after circular wrapping.

    1. Fills the buffer.
    2. Overwrites some entries.
    3. Samples many times.
    4. Checks if the physical indices sampled correspond uniformly to the
       currently valid games stored in the buffer.
    """
    buffer = empty_buffer
    B = buffer_config.buffer_size # e.g., 5
    num_overwrite = 2 # Overwrite 2 games
    num_total_games = B + num_overwrite # e.g., 7 games added in total

    # --- Fill and Overwrite Buffer ---
    games_added_data = {} # Store info about which game went where
    for i in range(num_total_games):
        game_len = TEST_GAME_LEN_SHORT + (i % 2) # Alternate lengths 6, 7
        game_start_val = float(i * 100) # Unique value for easy ID
        game = dummy_game_data_fn(game_len=game_len, start_val=game_start_val)
        buffer = add_game(buffer, game)
        # Record which game start value is at which physical index
        games_added_data[buffer.last_written_idx.item()] = game_start_val

    # After adding 7 games to buffer size 5:
    # Expected state:
    # current_size = 5
    # last_written_idx = 1 (indices: 0,1,2,3,4 -> 0 -> 1)
    # Physical Index 0: Contains game 5 (start_val 500)
    # Physical Index 1: Contains game 6 (start_val 600)
    # Physical Index 2: Contains game 2 (start_val 200)
    # Physical Index 3: Contains game 3 (start_val 300)
    # Physical Index 4: Contains game 4 (start_val 400)
    assert buffer.current_size == B
    assert buffer.last_written_idx == (num_total_games - 1) % B # Should be 1
    expected_vals_at_indices = {
        0: 500.0,
        1: 600.0,
        2: 200.0,
        3: 300.0,
        4: 400.0
    }
    for idx, val in expected_vals_at_indices.items():
         assert games_added_data[idx] == val, f"Error in test setup at index {idx}"

    # --- Sample Many Times ---
    # Sample more times than the buffer size to increase confidence
    num_samples = B * 20
    batch_size = 4 # Sample in small batches
    unroll_steps = 2
    n_step = 1
    discount = 0.99
    key = initial_key

    # Need to use the JITted version for the mapping logic to be active
    jitted_sample = jax.jit(
        partial(sample, batch_size=batch_size, unroll_steps=unroll_steps, n_step=n_step, discount=discount),
    )

    sampled_game_identifiers = [] # NEW: Store the inferred base identifier
    num_batches = num_samples // batch_size
    for _ in range(num_batches):
        batch, key = jitted_sample(buffer, key)
        # Check the first observation's value in each sampled trajectory
        # obs_traj shape: (batch_size, K+1, O) -> take [:, 0, 0]
        first_obs_values = batch.observations_traj[:, 0, 0] # Get value at t for each sample

        # Infer the original game's start_val by integer division
        # Since start_val was i * 100, dividing by 100 and taking int gives 'i'
        # Multiply back by 100 to get the original start_val identifier
        inferred_identifiers = (jnp.floor(first_obs_values / 100.0) * 100.0).astype(FDT)

        # sampled_start_values.extend(first_obs_values.tolist()) # OLD
        sampled_game_identifiers.extend(inferred_identifiers.tolist()) # NEW

    # --- Check Coverage ---
    # Count occurrences of each unique game identifier
    # counts = collections.Counter(sampled_start_values) # OLD
    counts = collections.Counter(sampled_game_identifiers) # NEW

    print("\nSampled Game Identifier Counts (Expected ~Uniform):")
    print(counts)

    # Check that *only* the currently valid game values were sampled
    valid_start_values = set(expected_vals_at_indices.values())
    sampled_identifier_set = set(counts.keys()) # Use the identifier set
    assert sampled_identifier_set == valid_start_values, \
        f"Sampled identifiers {sampled_identifier_set} don't match valid game values {valid_start_values}"

    # Check that all valid games were sampled at least once (high probability)
    assert len(counts) == B, f"Expected to sample {B} unique games, but got {len(counts)}"
# --- END OF FILE test_replay_buffer.py ---