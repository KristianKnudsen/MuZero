import pytest
import jax
import jax.numpy as jnp
import chex
from functools import partial
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Assume these are in the correct path or PYTHONPATH is set
from config import *
from tree_handler import TreeData, create_tree, reset_tree, add_dirichlet_noise # Import necessary tree functions
from nn_handler import NetworkOutputInitial, NetworkOutputRecurrent # Import network output types
# Import from the *corrected* run_mcts.py
from run_mcts import (
    run_mcts,
    MCTSInput,
    MCTSConfig,
    PuctConfig,
    DirichletConfig,
    BackConfig,
    _simulation_step, # If you want to test the step function directly
    SimulationLoopState,
    SimulationStepConfig,
    NetworkApplyFn # Import the type hint
)

# --- Constants for Testing ---
TEST_HIDDEN_SIZE = 16
TEST_NUM_ACTIONS = 4
TEST_OBS_DIM = 8
TEST_MAX_NODES = 64 # Keep relatively small for tests
TEST_NUM_SIMULATIONS = 8 # Reasonable number for basic checks

# --- Fixtures ---

@pytest.fixture
def initial_key():
    """Provides a deterministic JAX PRNG key for tests."""
    return jax.random.PRNGKey(42)

@pytest.fixture
def tree_structure_config():
    """Provides the static tree structure configuration."""
    return TreeStructureConfig(
        hidden_size=TEST_HIDDEN_SIZE,
        max_nodes=TEST_MAX_NODES,
        num_actions=TEST_NUM_ACTIONS
    )

@pytest.fixture
def mcts_config():
    """Provides a sample MCTSConfig."""
    return MCTSConfig(
        puct_config=PuctConfig(c1=1.25, c2=19652.0),
        dirichlet_config=DirichletConfig(dirichlet_alpha=0.3, dirichlet_epsilon=0.25),
        backup_config=BackConfig(discount=0.99, two_player_game=False),
        num_simulations=TEST_NUM_SIMULATIONS
    )

@pytest.fixture
def dummy_observation():
    """Provides a dummy observation input."""
    return jnp.zeros((TEST_OBS_DIM,), dtype=FDT)

@pytest.fixture
def dummy_hidden_state():
    """Provides a dummy hidden state."""
    return jnp.zeros((TEST_HIDDEN_SIZE,), dtype=FDT)

@pytest.fixture
def root_valid_mask():
    """Provides a sample valid mask for the root."""
    # Example: Actions 0, 1, 3 are valid
    mask = jnp.array([True, True, False, True], dtype=jnp.bool_)
    assert mask.shape == (TEST_NUM_ACTIONS,)
    return mask

@pytest.fixture
def mock_initial_variables():
    """Provides a simple mock network state (variables)."""
    # Can be more complex if testing state updates (e.g., BatchNorm)
    return {
        'params': {'layer1': jnp.ones((1,)), 'layer2': jnp.zeros((2,))},
        # Add 'batch_stats': {} here if your network uses BatchNorm and you mock updates
         'counter': jnp.array(0) # Example mutable state for testing updates
    }

# --- Mock Network Functions ---

def mock_apply_initial_fn(
    variables: chex.ArrayTree,
    observation: chex.Array,
    rngs: dict # We don't use rngs in this simple mock
) -> tuple[NetworkOutputInitial, chex.ArrayTree]:
    """Mock initial inference function."""
    chex.assert_shape(observation, (TEST_OBS_DIM,))
    # Return deterministic, simple outputs
    hidden_state = jnp.ones((TEST_HIDDEN_SIZE,), dtype=FDT) * variables['params']['layer1'][0]
    # Make policy uniform over valid actions initially (example)
    policy_logits = jnp.full((TEST_NUM_ACTIONS,), -1e5, dtype=FDT) # Set invalid low
    policy_logits = jnp.where(jnp.arange(TEST_NUM_ACTIONS) < TEST_NUM_ACTIONS - 1, 0.0, policy_logits) # Simple policy
    value = jnp.array(0.1, dtype=FDT)

    output = NetworkOutputInitial(
        hidden_state=hidden_state,
        policy_logits=policy_logits,
        value=value
    )
    # Simulate a state update (e.g., incrementing a counter)
    updated_variables = variables.copy()
    updated_variables['counter'] = variables['counter'] + 1
    return output, updated_variables


def mock_apply_recurrent_fn(
    variables: chex.ArrayTree,
    hidden_state: chex.Array,
    action: chex.Array,
    rngs: dict # We don't use rngs in this simple mock
) -> tuple[NetworkOutputRecurrent, chex.ArrayTree]:
    """Mock recurrent inference function."""
    chex.assert_shape(hidden_state, (TEST_HIDDEN_SIZE,))
    chex.assert_shape(action, ()) # Action is scalar index

    # Return deterministic, simple outputs based on action
    next_hidden_state = hidden_state + action.astype(FDT) # Dummy dynamics
    reward = (action.astype(FDT) * 0.1).astype(FDT) # Dummy reward
    # Make policy uniform (example)
    policy_logits = jnp.zeros((TEST_NUM_ACTIONS,), dtype=FDT)
    value = (0.2 + action.astype(FDT) * 0.05).astype(FDT) # Dummy value

    output = NetworkOutputRecurrent(
        hidden_state=next_hidden_state,
        reward=reward,
        policy_logits=policy_logits,
        value=value
    )
     # Simulate a state update (e.g., incrementing a counter)
    updated_variables = variables.copy()
    updated_variables['counter'] = variables['counter'] + 1
    return output, updated_variables

# Fixture for the MCTS input combining others
# This fixture now correctly uses the field name from the *updated* MCTSInput definition
@pytest.fixture
def mcts_input_data(mock_initial_variables, dummy_observation, root_valid_mask, mcts_config):
    return MCTSInput(
        initial_network_variables=mock_initial_variables, # Matches corrected MCTSInput
        root_observation=dummy_observation,
        root_valid_mask=root_valid_mask,
        mcts_config=mcts_config
    )

# --- Test Cases ---

def test_run_mcts_basic_execution(
    mcts_input_data: MCTSInput,
    initial_key: chex.PRNGKey,
    tree_structure_config: TreeStructureConfig
):
    """Tests if run_mcts completes without errors."""
    policy, final_tree, final_variables = run_mcts(
        mcts_input=mcts_input_data,
        key=initial_key,
        network_apply_initial_fn=mock_apply_initial_fn,
        network_apply_recurrent_fn=mock_apply_recurrent_fn,
        hidden_size=tree_structure_config.hidden_size,
        num_actions=tree_structure_config.num_actions,
        max_nodes=tree_structure_config.max_nodes
    )
    assert policy is not None
    assert final_tree is not None
    assert final_variables is not None

def test_run_mcts_output_shapes(
    mcts_input_data: MCTSInput,
    initial_key: chex.PRNGKey,
    tree_structure_config: TreeStructureConfig
):
    """Tests the output shapes of run_mcts."""
    policy, final_tree, final_variables = run_mcts(
        mcts_input=mcts_input_data,
        key=initial_key,
        network_apply_initial_fn=mock_apply_initial_fn,
        network_apply_recurrent_fn=mock_apply_recurrent_fn,
        hidden_size=tree_structure_config.hidden_size,
        num_actions=tree_structure_config.num_actions,
        max_nodes=tree_structure_config.max_nodes
    )

    # Policy shape
    chex.assert_shape(policy, (tree_structure_config.num_actions,))
    assert policy.dtype == FDT

    # Tree shape (check one representative field)
    assert isinstance(final_tree, TreeData)
    chex.assert_shape(final_tree.node_visits, (tree_structure_config.max_nodes,))

    # Network variables (check structure if complex, or just existence)
    assert isinstance(final_variables, dict)
    assert 'params' in final_variables
    assert 'counter' in final_variables


def test_run_mcts_policy_properties(
     mcts_input_data: MCTSInput,
     initial_key: chex.PRNGKey,
     tree_structure_config: TreeStructureConfig
):
    """Tests policy sum and masking."""
    policy, _, _ = run_mcts(
        mcts_input=mcts_input_data,
        key=initial_key,
        network_apply_initial_fn=mock_apply_initial_fn,
        network_apply_recurrent_fn=mock_apply_recurrent_fn,
        hidden_size=tree_structure_config.hidden_size,
        num_actions=tree_structure_config.num_actions,
        max_nodes=tree_structure_config.max_nodes
    )

    # Policy should sum to 1 (approximately)
    assert jnp.isclose(jnp.sum(policy), 1.0, atol=1e-6)

    # Policy should be zero where root_valid_mask is False
    expected_zeros = jnp.where(~mcts_input_data.root_valid_mask, 0.0, policy)
    assert jnp.allclose(policy, expected_zeros, atol=1e-7)

def test_run_mcts_visits_increase(
    mcts_input_data: MCTSInput,
    initial_key: chex.PRNGKey,
    tree_structure_config: TreeStructureConfig
):
    """Tests if root visits increase correctly."""
    policy, final_tree, _ = run_mcts(
        mcts_input=mcts_input_data,
        key=initial_key,
        network_apply_initial_fn=mock_apply_initial_fn,
        network_apply_recurrent_fn=mock_apply_recurrent_fn,
        hidden_size=tree_structure_config.hidden_size,
        num_actions=tree_structure_config.num_actions,
        max_nodes=tree_structure_config.max_nodes
    )

    root_visits = final_tree.children_visits[ROOT_INDEX]
    total_root_visits = jnp.sum(root_visits)

    # Total visits at the root should equal the number of simulations
    # (assuming no errors/loops prevented backup, which shouldn't happen here)
    assert total_root_visits == mcts_input_data.mcts_config.num_simulations

    # At least one valid action should have received visits
    assert jnp.any(root_visits[mcts_input_data.root_valid_mask] > 0)

    # Visits for invalid actions should remain 0
    assert jnp.all(root_visits[~mcts_input_data.root_valid_mask] == 0)


def test_run_mcts_network_state_update(
    mcts_input_data: MCTSInput,
    initial_key: chex.PRNGKey,
    tree_structure_config: TreeStructureConfig
):
    """Tests if the network state (variables) is updated and returned."""
    initial_vars = mcts_input_data.initial_network_variables # Access using the correct name
    _, _, final_variables = run_mcts(
        mcts_input=mcts_input_data,
        key=initial_key,
        network_apply_initial_fn=mock_apply_initial_fn, # Mock fn updates 'counter'
        network_apply_recurrent_fn=mock_apply_recurrent_fn, # Mock fn updates 'counter'
        hidden_size=tree_structure_config.hidden_size,
        num_actions=tree_structure_config.num_actions,
        max_nodes=tree_structure_config.max_nodes
    )

    # Check if the counter was updated
    # Initial call + num_simulations calls
    expected_counter = initial_vars['counter'] + 1 + mcts_input_data.mcts_config.num_simulations
    assert final_variables['counter'] == expected_counter
    # Check other parts are still there
    assert 'params' in final_variables

# --- (Optional test_simulation_step remains the same, but would need similar updates if uncommented) ---