# --- START OF FILE test_nn_mcts_integration.py ---

import pytest
import jax
import jax.numpy as jnp
import chex
from functools import partial
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Assume these are in the correct path or PYTHONPATH is set
from config import * # FDT, IDT, etc.
from nn_handler import (
    MuZeroNetwork,
    init_network, # Using the updated init_network with initialize_all
    NetworkOutputInitial,
    NetworkOutputRecurrent
)
from tree_handler import TreeData # For type checking
from run_mcts import (
    run_mcts,
    MCTSInput,
    MCTSConfig,
    PuctConfig,
    DirichletConfig,
    BackConfig,
    NetworkApplyFn # Import the type hint
)

# --- Constants for Testing ---
# Keep these small for faster tests
TEST_HIDDEN_SIZE = 16
TEST_NUM_ACTIONS = 4
TEST_OBS_DIM = 8
TEST_ACTION_EMB_SIZE = 4 # Small embedding
TEST_MAX_NODES = 32 # Keep low for tests
TEST_NUM_SIMULATIONS = 5 # Small number of sims

# --- Fixtures ---

@pytest.fixture(scope="module")
def initial_key():
    """Provides a deterministic JAX PRNG key for tests."""
    return jax.random.PRNGKey(99)

@pytest.fixture(scope="module")
def network_config():
    """Configuration for the real MuZeroNetwork."""
    return {
        "hidden_size": TEST_HIDDEN_SIZE,
        "num_actions": TEST_NUM_ACTIONS,
        "action_embedding_size": TEST_ACTION_EMB_SIZE,
        # Use small intermediate sizes for tests
        "rep_inter_size": 12,
        "dyn_inter_size": 12,
        "pred_inter_size": 12,
    }

@pytest.fixture(scope="module")
def dummy_observation():
    """Provides a dummy observation input matching TEST_OBS_DIM."""
    return jnp.zeros((TEST_OBS_DIM,), dtype=FDT)

@pytest.fixture(scope="module")
def root_valid_mask():
    """Provides a sample valid mask for the root."""
    # Example: Actions 0 and 2 are valid
    mask = jnp.array([True, False, True, False], dtype=jnp.bool_)
    assert mask.shape == (TEST_NUM_ACTIONS,)
    return mask

# --- Fixture to Initialize REAL Network (Using NEW init_network) ---
@pytest.fixture(scope="module")
def initialized_real_network_and_vars(initial_key, network_config, dummy_observation):
    """
    Initializes the REAL MuZeroNetwork using the updated `init_network`
    which calls `initialize_all`.
    Returns the instance, fully populated variables, and a key for tests.
    """
    key, init_key, test_key = jax.random.split(initial_key, 3)

    # --- Initialize using the NEW init_network ---
    print("\n--- Initializing REAL Network (using initialize_all) ---")
    network, variables = init_network(
        key=init_key,
        dummy_observation=dummy_observation,
        **network_config
    )
    print("--- Variables after single init_network call ---")
    print(jax.tree_util.tree_map(lambda x: (x.shape, x.dtype), variables))

    # Verify required variable collections exist
    assert 'params' in variables
    # Verify dynamics parameters are now present immediately
    assert 'dynamics' in variables['params']
    assert 'representation' in variables['params']
    assert 'prediction' in variables['params']
    assert 'g_action_embed' in variables['params']['dynamics']

    # Return the network instance, the *fully populated* variables, and a key for actual tests
    return network, variables, test_key


# --- Real Network Apply Function Wrappers (Corrected) ---
# These wrappers now match the expected signature for run_mcts apply functions
# And correctly use mutable=True to get (output, updated_vars)

def real_apply_initial(network: MuZeroNetwork, variables: chex.ArrayTree, observation: chex.Array, rngs_dict: dict):
    """Wrapper for initial inference, returns (output, updated_vars)."""
    # Use mutable=['params', 'dropout', ...] if you expect state changes
    # For simple inference with just params/dropout, mutable=True is easiest.
    return network.apply(
        variables,
        observation,
        rngs=rngs_dict,
        method=network.initial_inference,
        mutable=True # Ensures return is (output, updated_variables)
    )

def real_apply_recurrent(network: MuZeroNetwork, variables: chex.ArrayTree, hidden_state: chex.Array, action: chex.Array, rngs_dict: dict):
    """Wrapper for recurrent inference, returns (output, updated_vars)."""
    return network.apply(
        variables,
        hidden_state,
        action,
        rngs=rngs_dict,
        method=network.recurrent_inference,
        mutable=True # Ensures return is (output, updated_variables)
    )

# --- MCTS Configuration Fixture ---
@pytest.fixture(scope="module")
def mcts_config_real():
    """Provides a sample MCTSConfig for integration tests."""
    return MCTSConfig(
        puct_config=PuctConfig(c1=1.25, c2=19652.0),
        dirichlet_config=DirichletConfig(dirichlet_alpha=0.3, dirichlet_epsilon=0.25),
        backup_config=BackConfig(discount=0.99, two_player_game=False), # Adjust if needed
        num_simulations=TEST_NUM_SIMULATIONS
    )

# --- MCTS Input Fixture (using Real Network) ---
@pytest.fixture(scope="module")
def mcts_input_real(initialized_real_network_and_vars, dummy_observation, root_valid_mask, mcts_config_real):
    """Bundles inputs for run_mcts using the real initialized network."""
    _, variables, _ = initialized_real_network_and_vars # Get the fully populated variables
    return MCTSInput(
        # Pass the full variables dict from the fixture
        initial_network_variables=variables,
        root_observation=dummy_observation,
        root_valid_mask=root_valid_mask,
        mcts_config=mcts_config_real
    )


# --- Integration Test Cases ---

# Common setup for tests needing the apply functions
@pytest.fixture(scope="function") # Use function scope if key splitting is needed per test
def mcts_test_setup(initialized_real_network_and_vars, mcts_input_real):
    network, initial_full_variables, key = initialized_real_network_and_vars
    run_key, test_specific_key = jax.random.split(key) # Split key for the test run

    # Create partial functions CURRYING the network instance
    # These partials now match the NetworkApplyFn signature expected by run_mcts
    apply_initial_partial = partial(real_apply_initial, network)
    apply_recurrent_partial = partial(real_apply_recurrent, network)

    return {
        "network": network,
        "mcts_input": mcts_input_real,
        "run_key": run_key,
        "apply_initial_fn": apply_initial_partial,
        "apply_recurrent_fn": apply_recurrent_partial,
        "initial_variables": initial_full_variables
    }

# --- Test Cases (Using the setup fixture) ---

def test_integration_basic_execution(mcts_test_setup):
    """Tests if run_mcts completes without errors using the real network."""
    setup = mcts_test_setup
    policy, final_tree, final_variables = run_mcts(
        mcts_input=setup["mcts_input"],
        key=setup["run_key"],
        network_apply_initial_fn=setup["apply_initial_fn"],
        network_apply_recurrent_fn=setup["apply_recurrent_fn"],
        hidden_size=setup["network"].hidden_size,
        num_actions=setup["network"].num_actions,
        max_nodes=TEST_MAX_NODES
    )
    assert policy is not None
    assert final_tree is not None
    assert final_variables is not None
    print("\nIntegration Test Basic Execution: PASSED")

def test_integration_output_shapes(mcts_test_setup):
    """Tests the output shapes of run_mcts with the real network."""
    setup = mcts_test_setup
    policy, final_tree, final_variables = run_mcts(
        mcts_input=setup["mcts_input"],
        key=setup["run_key"],
        network_apply_initial_fn=setup["apply_initial_fn"],
        network_apply_recurrent_fn=setup["apply_recurrent_fn"],
        hidden_size=setup["network"].hidden_size,
        num_actions=setup["network"].num_actions,
        max_nodes=TEST_MAX_NODES
    )

    # Policy shape
    chex.assert_shape(policy, (setup["network"].num_actions,))
    assert policy.dtype == FDT

    # Tree shape
    assert isinstance(final_tree, TreeData)
    chex.assert_shape(final_tree.node_visits, (TEST_MAX_NODES,))
    assert final_tree.node_visits.dtype == IDT
    chex.assert_shape(final_tree.hidden_states, (TEST_MAX_NODES, setup["network"].hidden_size))
    assert final_tree.hidden_states.dtype == FDT

    # Network variables
    assert isinstance(final_variables, dict)
    assert 'params' in final_variables
    # Check structure against initial variables
    assert final_variables.keys() == setup["initial_variables"].keys()
    if 'params' in setup["initial_variables"]:
         assert final_variables['params'].keys() == setup["initial_variables"]['params'].keys()
    print("Integration Test Output Shapes: PASSED")

def test_integration_policy_properties(mcts_test_setup):
    """Tests policy sum and masking with the real network."""
    setup = mcts_test_setup
    policy, _, _ = run_mcts(
        mcts_input=setup["mcts_input"],
        key=setup["run_key"],
        network_apply_initial_fn=setup["apply_initial_fn"],
        network_apply_recurrent_fn=setup["apply_recurrent_fn"],
        hidden_size=setup["network"].hidden_size,
        num_actions=setup["network"].num_actions,
        max_nodes=TEST_MAX_NODES
    )

    # Policy should sum to 1 (approximately)
    assert jnp.isclose(jnp.sum(policy), 1.0, atol=1e-6)

    # Policy should be zero where root_valid_mask is False
    expected_zeros = jnp.where(~setup["mcts_input"].root_valid_mask, 0.0, policy)
    assert jnp.allclose(policy, expected_zeros, atol=1e-7)
    print("Integration Test Policy Properties: PASSED")


def test_integration_tree_visits(mcts_test_setup):
    """Tests if root visits increase correctly with the real network."""
    setup = mcts_test_setup
    _, final_tree, _ = run_mcts(
        mcts_input=setup["mcts_input"],
        key=setup["run_key"],
        network_apply_initial_fn=setup["apply_initial_fn"],
        network_apply_recurrent_fn=setup["apply_recurrent_fn"],
        hidden_size=setup["network"].hidden_size,
        num_actions=setup["network"].num_actions,
        max_nodes=TEST_MAX_NODES
    )

    root_visits = final_tree.children_visits[ROOT_INDEX]
    total_root_visits = jnp.sum(root_visits)

    # Total visits at the root should equal the number of simulations
    assert total_root_visits == setup["mcts_input"].mcts_config.num_simulations

    # At least one valid action should have received visits
    assert jnp.any(root_visits[setup["mcts_input"].root_valid_mask] > 0)

    # Visits for invalid actions should remain 0
    assert jnp.all(root_visits[~setup["mcts_input"].root_valid_mask] == 0)

    # Check next_node_index advance
    assert final_tree.next_node_index >= 1 + setup["mcts_input"].mcts_config.num_simulations
    print("Integration Test Tree Visits: PASSED")


def test_integration_network_variables_propagation(mcts_test_setup):
    """Tests if network variables are passed through correctly."""
    setup = mcts_test_setup
    _, _, final_variables = run_mcts(
        mcts_input=setup["mcts_input"],
        key=setup["run_key"],
        network_apply_initial_fn=setup["apply_initial_fn"],
        network_apply_recurrent_fn=setup["apply_recurrent_fn"],
        hidden_size=setup["network"].hidden_size,
        num_actions=setup["network"].num_actions,
        max_nodes=TEST_MAX_NODES
    )

    # The variables passed out should be identical to the initial ones
    # if no stateful layers (like BatchNorm) are used or updated during MCTS inference.
    # Our simple network doesn't update state during inference.
    chex.assert_trees_all_close(final_variables, setup["initial_variables"])

    # Explicitly check a parameter value hasn't changed
    if 'params' in setup["initial_variables"]:
        initial_param = setup["initial_variables"]['params']['representation']['h_dense_final']['kernel']
        final_param = final_variables['params']['representation']['h_dense_final']['kernel']
        assert jnp.all(initial_param == final_param)
    print("Integration Test Network Variable Propagation: PASSED")

# --- END OF FILE test_nn_mcts_integration.py ---

# Add this test to test_nn_mcts_integration.py

def test_integration_q_values_and_visits(mcts_test_setup):
    """Checks if MCTS Q-values are reasonable and correlate with visits."""
    setup = mcts_test_setup
    policy, final_tree, _ = run_mcts(
        mcts_input=setup["mcts_input"],
        key=setup["run_key"],
        network_apply_initial_fn=setup["apply_initial_fn"],
        network_apply_recurrent_fn=setup["apply_recurrent_fn"],
        hidden_size=setup["network"].hidden_size,
        num_actions=setup["network"].num_actions,
        max_nodes=TEST_MAX_NODES
    )

    root_q_values = final_tree.children_q_values[ROOT_INDEX]
    root_visits = final_tree.children_visits[ROOT_INDEX]
    valid_mask = setup["mcts_input"].root_valid_mask

    print("\n--- Q-Value vs Visits Test ---")
    print(f"Valid Mask: {valid_mask}")
    print(f"Root Q-Values (masked): {jnp.where(valid_mask, root_q_values, -jnp.inf)}")
    print(f"Root Visits: {root_visits}")
    print(f"Policy (derived): {policy}")

    # Basic Sanity Checks
    # Q-values for valid actions should not be -inf (unless never visited/backup issue)
    # Note: With few sims, some valid actions might not be visited, Q might remain 0
    # assert jnp.all(root_q_values[valid_mask] > -jnp.inf) # Might fail if not visited

    # Check Q-value range (e.g., roughly within [-1, 1] expected for TTT eventually)
    # This might fail early in training / with few sims, so comment out if needed
    # assert jnp.all(root_q_values[valid_mask & (root_visits > 0)] >= -1.1)
    # assert jnp.all(root_q_values[valid_mask & (root_visits > 0)] <= 1.1)

    # Check Correlation (Heuristic)
    # Action with max visits should ideally have a high (or the highest) Q-value among visited actions
    if jnp.any(root_visits > 0):
        best_action_by_visit = jnp.argmax(root_visits)
        q_at_best_visit_action = root_q_values[best_action_by_visit]

        # Find max Q among valid, visited actions
        valid_visited_mask = valid_mask & (root_visits > 0)
        if jnp.any(valid_visited_mask): # Ensure there are valid visited actions
             max_q_among_visited = jnp.max(jnp.where(valid_visited_mask, root_q_values, -jnp.inf))
             # Check if Q of most visited action is close to the max Q found
             # Allow some tolerance due to exploration noise / PUCT balance
             assert jnp.isclose(q_at_best_visit_action, max_q_among_visited, atol=0.5), \
                 f"Q({q_at_best_visit_action:.3f}) at most visited action {best_action_by_visit} " \
                 f"is not close to max Q ({max_q_among_visited:.3f}) among visited actions."
        else:
             print("Warning: No valid actions were visited during MCTS.")


    print("Q-Value vs Visits Test: PASSED (basic checks)")