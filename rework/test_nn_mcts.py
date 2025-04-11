# --- START OF FILE test_nn_mcts_integration.py ---

import pytest
import jax
import jax.numpy as jnp
import chex
from functools import partial

# Assume these are in the correct path or PYTHONPATH is set
from config import * # FDT, IDT, etc.
from nn_handler import (
    MuZeroNetwork,
    init_network, # Real network init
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

# --- Fixture to Initialize REAL Network (Handles Lazy Init) ---
@pytest.fixture(scope="module")
def initialized_real_network_and_vars(initial_key, network_config, dummy_observation):
    """
    Initializes the REAL MuZeroNetwork, ensuring all parameters (including dynamics)
    are created before tests run.
    Returns the instance, fully populated variables, and a key for tests.
    """
    key, init_key, trigger_key, test_key = jax.random.split(initial_key, 4)

    # --- Step 1: Initialize via initial_inference ---
    print("\n--- Initializing REAL Network (via initial_inference) ---")
    network, initial_variables = init_network(
        key=init_key,
        dummy_observation=dummy_observation,
        **network_config
    )
    print("--- Variables after initial init ---")
    print(jax.tree_util.tree_map(lambda x: x.shape, initial_variables))
    # Dynamics should NOT be present yet
    assert 'dynamics' not in initial_variables['params']

    # --- Step 2: Trigger Dynamics Param Creation via apply ---
    print("\n--- Triggering REAL recurrent param creation via apply ---")
    dummy_hidden_for_init = jnp.zeros((network_config['hidden_size'],), dtype=FDT)
    dummy_action_for_init = jnp.array(0, dtype=jnp.int32) # Scalar action index

    # Need 'params' RNG for the apply call to initialize new params
    params_trigger_key, dropout_trigger_key = jax.random.split(trigger_key)

    try:
        # Call apply with the *current* variables.
        # Provide the 'params' RNG needed for initialization within apply.
        # Allow the 'params' collection to be mutated.
        # We only care about the updated_variables dict here.
        _, updated_variables = network.apply(
            initial_variables, # Pass the existing variables
            dummy_hidden_for_init,
            dummy_action_for_init,
            method=network.recurrent_inference,
            rngs={'params': params_trigger_key, 'dropout': dropout_trigger_key},
            mutable=['params'] # IMPORTANT: Allow 'params' collection to be added to
        )
        print("--- Variables after recurrent trigger ---")
        print(jax.tree_util.tree_map(lambda x: x.shape, updated_variables))
        # Dynamics should NOW be present
        assert 'dynamics' in updated_variables['params']
        assert 'g_action_embed' in updated_variables['params']['dynamics']

        # Use the fully populated variables for subsequent tests
        variables = updated_variables

    except Exception as e:
        print("!!! ERROR during REAL network recurrent trigger apply !!!")
        print(f"Variables before apply: {jax.tree_util.tree_map(lambda x: x.shape, initial_variables)}")
        raise e

    # Return the network instance, the *fully populated* variables, and a key for actual tests
    return network, variables, test_key


# --- Real Network Apply Function Wrappers ---

@partial(jax.jit, static_argnums=(0,)) # JIT the wrapper
def real_apply_initial_fn_wrapper(
    network: MuZeroNetwork, # Pass network instance statically
    variables: chex.ArrayTree,
    observation: chex.Array,
    rngs: dict
) -> tuple[NetworkOutputInitial, chex.ArrayTree]:
    """Wrapper for initial inference using the real network."""
    # network.apply handles variables immutably by default unless mutable is specified
    output = network.apply(variables, observation, method=network.initial_inference, rngs=rngs)
    # In inference, variables are typically not modified unless using stateful layers (like BatchNorm)
    # For this simple network, we expect variables to remain the same.
    # If BatchNorm were used, apply would need mutable=['batch_stats'] and return updated vars.
    return output, variables # Return original variables if no stateful ops used during inference


@partial(jax.jit, static_argnums=(0,)) # JIT the wrapper
def real_apply_recurrent_fn_wrapper(
    network: MuZeroNetwork, # Pass network instance statically
    variables: chex.ArrayTree,
    hidden_state: chex.Array,
    action: chex.Array,
    rngs: dict
) -> tuple[NetworkOutputRecurrent, chex.ArrayTree]:
    """Wrapper for recurrent inference using the real network."""
    output = network.apply(variables, hidden_state, action, method=network.recurrent_inference, rngs=rngs)
    # Same reasoning as above regarding variable updates during inference
    return output, variables

# --- MCTS Configuration Fixture ---
@pytest.fixture(scope="module")
def mcts_config_real():
    """Provides a sample MCTSConfig for integration tests."""
    return MCTSConfig(
        puct_config=PuctConfig(c1=1.25, c2=19652.0),
        dirichlet_config=DirichletConfig(dirichlet_alpha=0.3, dirichlet_epsilon=0.25),
        backup_config=BackConfig(discount=0.99, two_player_game=False),
        num_simulations=TEST_NUM_SIMULATIONS
    )

# --- MCTS Input Fixture (using Real Network) ---
@pytest.fixture(scope="module")
def mcts_input_real(initialized_real_network_and_vars, dummy_observation, root_valid_mask, mcts_config_real):
    """Bundles inputs for run_mcts using the real initialized network."""
    _, variables, _ = initialized_real_network_and_vars # Get the fully populated variables
    return MCTSInput(
        initial_network_variables=variables, # Use the variables from the fixture
        root_observation=dummy_observation,
        root_valid_mask=root_valid_mask,
        mcts_config=mcts_config_real
    )


# --- Integration Test Cases ---

def test_integration_basic_execution(
    initialized_real_network_and_vars,
    mcts_input_real: MCTSInput
):
    """Tests if run_mcts completes without errors using the real network."""
    network, _, key = initialized_real_network_and_vars
    run_key, _ = jax.random.split(key)

    # Prepare partial functions with the network instance
    apply_initial_partial = partial(real_apply_initial_fn_wrapper, network)
    apply_recurrent_partial = partial(real_apply_recurrent_fn_wrapper, network)


    policy, final_tree, final_variables = run_mcts(
        mcts_input=mcts_input_real,
        key=run_key,
        network_apply_initial_fn=apply_initial_partial, # Use real network wrapper
        network_apply_recurrent_fn=apply_recurrent_partial, # Use real network wrapper
        hidden_size=network.hidden_size, # Get from network instance
        num_actions=network.num_actions, # Get from network instance
        max_nodes=TEST_MAX_NODES
    )

    assert policy is not None
    assert final_tree is not None
    assert final_variables is not None
    print("\nIntegration Test Basic Execution: PASSED")

def test_integration_output_shapes(
     initialized_real_network_and_vars,
     mcts_input_real: MCTSInput
):
    """Tests the output shapes of run_mcts with the real network."""
    network, _, key = initialized_real_network_and_vars
    run_key, _ = jax.random.split(key)

    # Prepare partial functions
    apply_initial_partial = partial(real_apply_initial_fn_wrapper, network)
    apply_recurrent_partial = partial(real_apply_recurrent_fn_wrapper, network)

    policy, final_tree, final_variables = run_mcts(
        mcts_input=mcts_input_real,
        key=run_key,
        network_apply_initial_fn=apply_initial_partial,
        network_apply_recurrent_fn=apply_recurrent_partial,
        hidden_size=network.hidden_size,
        num_actions=network.num_actions,
        max_nodes=TEST_MAX_NODES
    )

    # Policy shape
    chex.assert_shape(policy, (network.num_actions,))
    assert policy.dtype == FDT

    # Tree shape (check one representative field)
    assert isinstance(final_tree, TreeData)
    chex.assert_shape(final_tree.node_visits, (TEST_MAX_NODES,))
    assert final_tree.node_visits.dtype == IDT
    chex.assert_shape(final_tree.hidden_states, (TEST_MAX_NODES, network.hidden_size))
    assert final_tree.hidden_states.dtype == FDT

    # Network variables
    assert isinstance(final_variables, dict)
    assert 'params' in final_variables
    # Check that the structure matches the initially fully populated variables
    assert final_variables.keys() == mcts_input_real.initial_network_variables.keys()
    assert final_variables['params'].keys() == mcts_input_real.initial_network_variables['params'].keys()
    print("Integration Test Output Shapes: PASSED")


def test_integration_policy_properties(
      initialized_real_network_and_vars,
      mcts_input_real: MCTSInput
):
    """Tests policy sum and masking with the real network."""
    network, _, key = initialized_real_network_and_vars
    run_key, _ = jax.random.split(key)

    # Prepare partial functions
    apply_initial_partial = partial(real_apply_initial_fn_wrapper, network)
    apply_recurrent_partial = partial(real_apply_recurrent_fn_wrapper, network)

    policy, _, _ = run_mcts(
        mcts_input=mcts_input_real,
        key=run_key,
        network_apply_initial_fn=apply_initial_partial,
        network_apply_recurrent_fn=apply_recurrent_partial,
        hidden_size=network.hidden_size,
        num_actions=network.num_actions,
        max_nodes=TEST_MAX_NODES
    )

    # Policy should sum to 1 (approximately)
    assert jnp.isclose(jnp.sum(policy), 1.0, atol=1e-6)

    # Policy should be zero where root_valid_mask is False
    expected_zeros = jnp.where(~mcts_input_real.root_valid_mask, 0.0, policy)
    assert jnp.allclose(policy, expected_zeros, atol=1e-7)
    print("Integration Test Policy Properties: PASSED")


def test_integration_tree_visits(
       initialized_real_network_and_vars,
       mcts_input_real: MCTSInput
):
    """Tests if root visits increase correctly with the real network."""
    network, _, key = initialized_real_network_and_vars
    run_key, _ = jax.random.split(key)

    # Prepare partial functions
    apply_initial_partial = partial(real_apply_initial_fn_wrapper, network)
    apply_recurrent_partial = partial(real_apply_recurrent_fn_wrapper, network)

    policy, final_tree, _ = run_mcts(
        mcts_input=mcts_input_real,
        key=run_key,
        network_apply_initial_fn=apply_initial_partial,
        network_apply_recurrent_fn=apply_recurrent_partial,
        hidden_size=network.hidden_size,
        num_actions=network.num_actions,
        max_nodes=TEST_MAX_NODES
    )

    root_visits = final_tree.children_visits[ROOT_INDEX]
    total_root_visits = jnp.sum(root_visits)

    # Total visits at the root should equal the number of simulations
    assert total_root_visits == mcts_input_real.mcts_config.num_simulations

    # At least one valid action should have received visits (unless policy was pathologically bad)
    assert jnp.any(root_visits[mcts_input_real.root_valid_mask] > 0)

    # Visits for invalid actions should remain 0
    assert jnp.all(root_visits[~mcts_input_real.root_valid_mask] == 0)

    # Check if next_node_index advanced
    # It should be 1 (root) + num_simulations (each sim adds one node)
    # This assumes no nodes were revisited during selection before expansion,
    # which is likely for small num_simulations but not guaranteed.
    # A weaker check is that it's > 1.
    # Note: >= is safer than == due to potential selection revisiting
    assert final_tree.next_node_index >= 1 + mcts_input_real.mcts_config.num_simulations
    print("Integration Test Tree Visits: PASSED")


def test_integration_network_variables_propagation(
       initialized_real_network_and_vars,
       mcts_input_real: MCTSInput
):
    """Tests if network variables are passed through correctly."""
    network, initial_full_variables, key = initialized_real_network_and_vars
    run_key, _ = jax.random.split(key)

    # Prepare partial functions
    apply_initial_partial = partial(real_apply_initial_fn_wrapper, network)
    apply_recurrent_partial = partial(real_apply_recurrent_fn_wrapper, network)

    _, _, final_variables = run_mcts(
        mcts_input=mcts_input_real, # Contains the initial_full_variables
        key=run_key,
        network_apply_initial_fn=apply_initial_partial,
        network_apply_recurrent_fn=apply_recurrent_partial,
        hidden_size=network.hidden_size,
        num_actions=network.num_actions,
        max_nodes=TEST_MAX_NODES
    )

    # Since our network has no stateful layers (like BatchNorm) used during inference,
    # the variables dict passed out should be identical in structure and value
    # to the fully initialized variables passed in.
    # We use tree_map to compare values.
    chex.assert_trees_all_close(final_variables, initial_full_variables)

    # Explicitly check a parameter value hasn't changed
    initial_param = initial_full_variables['params']['representation']['h_dense_final']['kernel']
    final_param = final_variables['params']['representation']['h_dense_final']['kernel']
    assert jnp.all(initial_param == final_param)
    print("Integration Test Network Variable Propagation: PASSED")

# --- END OF FILE test_nn_mcts_integration.py ---