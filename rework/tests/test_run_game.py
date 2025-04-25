# --- START OF FILE test_run_game.py ---

import pytest
import jax
import jax.numpy as jnp
import chex
from functools import partial
from typing import Tuple, Any, Dict
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Assume imports from your project are correct
from config import *
from ReplayBuffer import ReplayBuffer, GameData, create_replay_buffer, add_game, BufferConfig
from nn_handler import NetworkOutputInitial, NetworkOutputRecurrent # Assuming defined
from tree_handler import TreeData # Assuming defined
from run_mcts import MCTSInput, MCTSConfig, PuctConfig, DirichletConfig, BackConfig, run_mcts, NetworkApplyFn
# Import the NON-JITTED version of run_episode_and_store
from run_game import run_episode_and_store, EpisodeRunnerConfig, EnvState, EnvResetFn, EnvStepFn

# --- Constants for Testing (TicTacToe specific) ---
TEST_OBS_DIM = 9    # 9 squares flattened
TEST_NUM_ACTIONS = 9 # 9 squares to play on
TEST_HIDDEN_SIZE = 16
TEST_MAX_NODES = 64 # Increased slightly for potentially longer TTT games/searches
TEST_NUM_SIMULATIONS = 16 # More sims might be needed for reasonable TTT play
TEST_MAX_EPISODE_STEPS = 10 # Max 9 moves + buffer
TEST_BUFFER_SIZE = 50 # Increased buffer size
TEST_MAX_GAME_LEN_BUFFER = 10 # TTT games are short

# --- Mock TicTacToe Environment ---

@chex.dataclass(frozen=True)
class MockTTTState:
    board: chex.Array # Shape (9,) 0=empty, 1=X, -1=O
    player_to_move: IDT # 1 for X, -1 for O

def mock_ttt_reset(key: chex.PRNGKey) -> Tuple[MockTTTState, chex.Array]:
    """Resets mock TTT env."""
    state = MockTTTState(board=jnp.zeros(TEST_OBS_DIM, dtype=IDT), player_to_move=IDT(1))
    # Observation could be just the board, or board + player to move
    obs = state.board.astype(FDT) # Simple obs: just the board state as float
    return state, obs

def mock_ttt_get_valid_mask(state: MockTTTState) -> chex.Array:
    """Returns boolean mask of valid moves (empty squares)."""
    return (state.board == 0).astype(jnp.bool_)

def mock_ttt_step(key: chex.PRNGKey, state: MockTTTState, action: IDT) -> Tuple[MockTTTState, chex.Array, FDT, jnp.bool_, dict]:
    """Steps mock TTT env. Very simplified logic."""
    # Assume action is always valid for mock step (caller should ensure)
    new_board = state.board.at[action].set(state.player_to_move)
    next_player = -state.player_to_move

    # Super simple win/done check (any 3 in a row - check rows only)
    done = False
    reward = FDT(0.0)
    if jnp.any(jnp.sum(new_board.reshape(3, 3), axis=1) == 3 * state.player_to_move) or \
       jnp.any(jnp.sum(new_board.reshape(3, 3), axis=1) == -3 * state.player_to_move):
        done = True
        reward = FDT(1.0) if state.player_to_move == 1 else FDT(-1.0) # Win for current player

    # Check for draw (no empty squares left and not done)
    if jnp.all(new_board != 0) and not done:
        done = True
        reward = FDT(0.0) # Draw

    next_state = MockTTTState(board=new_board, player_to_move=next_player)
    next_obs = next_state.board.astype(FDT)
    info = {}
    return next_state, next_obs, reward, done, info

# --- Mock Network Functions (reuse previous ones, ensure compatible shapes) ---

@chex.dataclass(frozen=True)
class MockNetworkVariables:
    params: dict
    counter: IDT

def mock_apply_initial_fn(
    variables: MockNetworkVariables, observation: chex.Array, rngs: Dict[str, chex.PRNGKey]
) -> tuple[NetworkOutputInitial, MockNetworkVariables]:
    chex.assert_shape(observation, (TEST_OBS_DIM,))
    hidden_state = jnp.ones((TEST_HIDDEN_SIZE,), dtype=FDT) * jnp.mean(observation)
    policy_logits = jnp.arange(TEST_NUM_ACTIONS, 0, -1, dtype=FDT) # Simple fixed prior
    value = jnp.array(0.0, dtype=FDT) # Start with 0 value expectation
    output = NetworkOutputInitial(hidden_state=hidden_state, policy_logits=policy_logits, value=value)
    updated_variables = variables.replace(counter=variables.counter + 1)
    return output, updated_variables

def mock_apply_recurrent_fn(
    variables: MockNetworkVariables, hidden_state: chex.Array, action: IDT, rngs: Dict[str, chex.PRNGKey]
) -> tuple[NetworkOutputRecurrent, MockNetworkVariables]:
    chex.assert_shape(hidden_state, (TEST_HIDDEN_SIZE,))
    chex.assert_shape(action, ())
    action_f = action.astype(FDT)
    next_hidden_state = hidden_state + action_f * 0.1
    reward_pred = jnp.array(0.0, dtype=FDT) # Predict 0 reward during game
    policy_logits = jnp.zeros((TEST_NUM_ACTIONS,), dtype=FDT).at[action % TEST_NUM_ACTIONS].set(1.0)
    value = jnp.tanh(jnp.mean(next_hidden_state)) # Value based on next state mean
    output = NetworkOutputRecurrent(hidden_state=next_hidden_state, reward=reward_pred, policy_logits=policy_logits, value=value)
    updated_variables = variables.replace(counter=variables.counter + 1)
    return output, updated_variables

# --- Fixtures ---

@pytest.fixture
def initial_key() -> chex.PRNGKey:
    return jax.random.PRNGKey(123)

@pytest.fixture
def buffer_config() -> BufferConfig:
    # Config specifically for TicTacToe tests
    return BufferConfig(
        buffer_size=TEST_BUFFER_SIZE,
        max_game_len=TEST_MAX_GAME_LEN_BUFFER,
        obs_dim=TEST_OBS_DIM, # Vector obs
        # obs_shape=None, # Not needed if using obs_dim
        # obs_dtype=FDT,    # Set dtype if needed, defaults likely okay
        num_actions=TEST_NUM_ACTIONS
    )

@pytest.fixture
def mcts_config() -> MCTSConfig:
    # Use two_player_game=True for TicTacToe backup logic
    return MCTSConfig(
        puct_config=PuctConfig(c1=1.25, c2=19652.0),
        dirichlet_config=DirichletConfig(dirichlet_alpha=0.3, dirichlet_epsilon=0.1), # Add slight noise
        backup_config=BackConfig(discount=1.0, two_player_game=True), # Discount=1, 2-player game
        num_simulations=TEST_NUM_SIMULATIONS
    )

@pytest.fixture
def runner_config(mcts_config: MCTSConfig) -> EpisodeRunnerConfig:
    """Runner config for TTT."""
    return EpisodeRunnerConfig(
        mcts_config=mcts_config,
        max_steps_per_episode=TEST_MAX_EPISODE_STEPS,
        action_select_temperature=0.0 # Greedy play for tests
    )

@pytest.fixture
def initial_variables() -> MockNetworkVariables:
    return MockNetworkVariables(params={'layer': jnp.ones(1)}, counter=jnp.array(0, dtype=IDT))

@pytest.fixture
def empty_buffer(buffer_config: BufferConfig) -> ReplayBuffer:
    return create_replay_buffer(buffer_config)

@pytest.fixture
def mcts_static_config() -> Dict[str, int]:
    # Static args needed for the *run_mcts* call inside run_episode
    return {
        "hidden_size": TEST_HIDDEN_SIZE,
        "num_actions": TEST_NUM_ACTIONS,
        "max_nodes": TEST_MAX_NODES,
    }

# --- Test Cases ---

def test_run_ttt_episode_basic(
    empty_buffer: ReplayBuffer,
    initial_variables: MockNetworkVariables,
    initial_key: chex.PRNGKey,
    runner_config: EpisodeRunnerConfig,
    buffer_config: BufferConfig,
    mcts_static_config: Dict[str, int]
):
    """Tests running one TTT episode adds data."""
    updated_buffer, final_vars, next_key, total_reward = run_episode_and_store(
        initial_buffer=empty_buffer,
        initial_network_variables=initial_variables,
        initial_key=initial_key,
        runner_config=runner_config,
        env_reset_fn=mock_ttt_reset,
        env_step_fn=mock_ttt_step,
        env_get_valid_mask_fn=mock_ttt_get_valid_mask, # <<< Pass mask fn
        network_apply_initial_fn=mock_apply_initial_fn,
        network_apply_recurrent_fn=mock_apply_recurrent_fn,
        buffer_config=buffer_config,
        mcts_static_config=mcts_static_config
    )

    assert isinstance(updated_buffer, ReplayBuffer)
    assert isinstance(final_vars, MockNetworkVariables)
    assert updated_buffer.current_size == 1, "Buffer should have one game"
    assert updated_buffer.last_written_idx == 0
    # Check game length stored is positive
    game_len = updated_buffer.last_valid_index[0] + 1
    assert game_len > 0
    assert game_len <= TEST_MAX_EPISODE_STEPS

def test_run_ttt_valid_actions_chosen(
    empty_buffer: ReplayBuffer,
    initial_variables: MockNetworkVariables,
    initial_key: chex.PRNGKey,
    runner_config: EpisodeRunnerConfig, # Greedy
    buffer_config: BufferConfig,
    mcts_static_config: Dict[str, int]
):
    """Tests that actions stored in the buffer correspond to valid moves."""
    updated_buffer, _, _, _ = run_episode_and_store(
        initial_buffer=empty_buffer,
        initial_network_variables=initial_variables,
        initial_key=initial_key,
        runner_config=runner_config, # Greedy
        env_reset_fn=mock_ttt_reset,
        env_step_fn=mock_ttt_step,
        env_get_valid_mask_fn=mock_ttt_get_valid_mask,
        network_apply_initial_fn=mock_apply_initial_fn,
        network_apply_recurrent_fn=mock_apply_recurrent_fn,
        buffer_config=buffer_config,
        mcts_static_config=mcts_static_config
    )

    game_len = updated_buffer.last_valid_index[0] + 1
    stored_obs = updated_buffer.observations[0, :game_len]
    stored_actions = updated_buffer.actions[0, :game_len]

    # Reconstruct board state and check if action was valid at that point
    board = np.zeros(TEST_OBS_DIM, dtype=np.int32)
    player = 1
    for t in range(game_len.item()): # Use .item() as game_len is JAX array
        # Check if the observation matches the reconstructed board state (approx)
        # Note: stored_obs[t] is the state *before* action stored_actions[t] is taken
        # chex.assert_trees_all_close(jnp.round(stored_obs[t]), board.astype(FDT), atol=1e-6) # Allow for float conversion

        action_taken = stored_actions[t].item()
        # Check if the square chosen was empty *before* the move
        assert board[action_taken] == 0, f"Step {t}: Action {action_taken} was played on non-empty square"

        # Update board state for next check
        board[action_taken] = player
        player *= -1


def test_run_ttt_network_calls(
    empty_buffer: ReplayBuffer,
    initial_variables: MockNetworkVariables,
    initial_key: chex.PRNGKey,
    runner_config: EpisodeRunnerConfig,
    buffer_config: BufferConfig,
    mcts_static_config: Dict[str, int]
):
    """Check the number of network calls matches expectations."""
    # Need to know how many steps the game took
    # Run once to get game length
    buf1, _, _, _ = run_episode_and_store(
        initial_buffer=empty_buffer, initial_network_variables=initial_variables, initial_key=initial_key,
        runner_config=runner_config, env_reset_fn=mock_ttt_reset, env_step_fn=mock_ttt_step,
        env_get_valid_mask_fn=mock_ttt_get_valid_mask, network_apply_initial_fn=mock_apply_initial_fn,
        network_apply_recurrent_fn=mock_apply_recurrent_fn, buffer_config=buffer_config,
        mcts_static_config=mcts_static_config
    )
    game_len = buf1.last_valid_index[0] + 1

    # Rerun with fresh counter to check final count
    key1, key2 = jax.random.split(initial_key)
    fresh_vars = initial_variables.replace(counter=jnp.array(0, dtype=IDT))
    _, final_vars, _, _ = run_episode_and_store(
        initial_buffer=empty_buffer, initial_network_variables=fresh_vars, initial_key=key2,
        runner_config=runner_config, env_reset_fn=mock_ttt_reset, env_step_fn=mock_ttt_step,
        env_get_valid_mask_fn=mock_ttt_get_valid_mask, network_apply_initial_fn=mock_apply_initial_fn,
        network_apply_recurrent_fn=mock_apply_recurrent_fn, buffer_config=buffer_config,
        mcts_static_config=mcts_static_config
    )

    # Expected calls: game_len * (1 initial + num_simulations recurrent)
    num_sims = runner_config.mcts_config.num_simulations
    expected_calls = game_len * (1 + num_sims)
    chex.assert_trees_all_equal(final_vars.counter, expected_calls)


# Add more tests as needed:
# - Test with sampling temperature > 0
# - Test specific win/loss/draw scenarios if mock env allows
# - Test reward values stored

# --- END OF FILE test_run_game.py ---