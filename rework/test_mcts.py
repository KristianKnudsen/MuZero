# --- START OF FILE test_mcts.py ---

import pytest
import jax
import jax.numpy as jnp
import chex
from functools import partial
from typing import Callable

# Imports from our project files
from config import * # Import all config dataclasses
from tree_handler import (
    TreeData, create_tree, reset_tree, add_dirichlet_noise,
    select_best_child, expand_node, backup, # Import necessary tree_handler functions
    ROOT_INDEX, UNVISITED, IDT, FDT
)
from run_mcts import (
    MCTSConfig, SimulationStepConfig, SimulationLoopState, MCTSInput, # Import MCTS dataclasses
    run_mcts, _select_leaf, _simulation_step # Import MCTS functions to test
)

# --- Constants for Testing ---
TEST_HIDDEN_SIZE = 16
TEST_NUM_ACTIONS = 4
TEST_MAX_NODES = 50 # Should be >= num_simulations + 1 for most tests
TEST_OBS_SHAPE = (8,) # Example observation shape

# --- Dummy Network Implementation ---

@chex.dataclass(frozen=True)
class DummyNetworkOutputInitial:
    hidden_state: chex.Array
    policy_logits: chex.Array
    value: chex.Array # Scalar

@chex.dataclass(frozen=True)
class DummyNetworkOutputRecurrent:
    hidden_state: chex.Array
    reward: chex.Array # Scalar
    policy_logits: chex.Array
    value: chex.Array # Scalar

# Use global scope for dummy functions so JIT can treat them as static
def dummy_initial_fn(network_state, observation, **kwargs):
    # print("Dummy initial_fn called") # Keep commented out unless debugging JIT issues
    dummy_hidden = jnp.zeros((TEST_HIDDEN_SIZE,), dtype=FDT)
    dummy_logits = jnp.zeros((TEST_NUM_ACTIONS,), dtype=FDT)
    dummy_value = jnp.array(0.0, dtype=FDT)
    output = DummyNetworkOutputInitial(
        hidden_state=dummy_hidden, policy_logits=dummy_logits, value=dummy_value
    )
    return output, network_state # Return unchanged state

def dummy_recurrent_fn(network_state, hidden_state, action, **kwargs):
    # print(f"Dummy recurrent_fn called with action: {action}") # Keep commented out
    dummy_next_hidden = jnp.zeros((TEST_HIDDEN_SIZE,), dtype=FDT)
    dummy_reward = jnp.array(0.0, dtype=FDT)
    dummy_logits = jnp.zeros((TEST_NUM_ACTIONS,), dtype=FDT)
    dummy_value = jnp.array(0.0, dtype=FDT)
    output = DummyNetworkOutputRecurrent(
        hidden_state=dummy_next_hidden, reward=dummy_reward,
        policy_logits=dummy_logits, value=dummy_value
    )
    return output, network_state # Return unchanged state

# --- Fixtures ---

@pytest.fixture
def key() -> chex.PRNGKey:
    """Provides a JAX PRNG key."""
    return jax.random.PRNGKey(123)

@pytest.fixture
def tree_structure_config() -> TreeStructureConfig:
    return TreeStructureConfig(
        hidden_size=TEST_HIDDEN_SIZE,
        max_nodes=TEST_MAX_NODES,
        num_actions=TEST_NUM_ACTIONS
    )

@pytest.fixture
def puct_config() -> PuctConfig:
    return PuctConfig(c1=jnp.array(1.25, dtype=fdt), c2=jnp.array(19652.0, dtype=fdt))

@pytest.fixture
def dirichlet_config() -> DirichletConfig:
    return DirichletConfig(
        dirichlet_alpha=jnp.array(0.3, dtype=fdt),
        dirichlet_epsilon=jnp.array(0.25, dtype=fdt)
    )
@pytest.fixture
def backup_config_sp() -> BackConfig:
    """Backup config for single-player."""
    return BackConfig(discount=jnp.array(0.99, dtype=fdt), two_player_game=False)

@pytest.fixture
def backup_config_2p() -> BackConfig:
    """Backup config for two-player."""
    return BackConfig(discount=jnp.array(0.99, dtype=fdt), two_player_game=True)

# MCTSConfig fixture using other fixtures
@pytest.fixture
@pytest.mark.parametrize("num_simulations", [8, 1]) # Test with different sim counts
def mcts_config(
    # tree_structure_config: TreeStructureConfig, # Not needed if shapes are static args
    puct_config: PuctConfig,
    dirichlet_config: DirichletConfig,
    backup_config_sp: BackConfig, # Default to single player for most tests
    num_simulations: int
) -> MCTSConfig:
    return MCTSConfig(
        # tree_structure=tree_structure_config, # Removed as shapes are static now
        puct_config=puct_config,
        dirichlet_config=dirichlet_config,
        backup_config=backup_config_sp,
        num_simulations=num_simulations
    )

# Fixture for SimulationStepConfig
@pytest.fixture
def simulation_step_config(backup_config_sp: BackConfig, puct_config: PuctConfig) -> SimulationStepConfig:
     return SimulationStepConfig(backup_config=backup_config_sp, puct_config=puct_config)

# Fixture for dummy network state (can be simple)
@pytest.fixture
def dummy_initial_net_state() -> dict:
    return {} # Empty dict works for dummy functions

# Fixture for initial tree state (reset)
@pytest.fixture
def initial_tree(tree_structure_config: TreeStructureConfig) -> TreeData:
    """Provides a basic, empty tree."""
    return create_tree(tree_structure_config)

@pytest.fixture
def root_data_dummy(tree_structure_config: TreeStructureConfig) -> RootData:
    """Provides dummy root data (matching dummy network outputs)."""
    return RootData(
        hidden_state=jnp.zeros((tree_structure_config.hidden_size,), dtype=FDT),
        policy_logits=jnp.zeros((tree_structure_config.num_actions,), dtype=FDT),
        value=jnp.array(0.0, dtype=FDT),
        valid_actions_mask=jnp.ones((tree_structure_config.num_actions,), dtype=IDT) # All valid
    )

@pytest.fixture
def reset_tree_state(initial_tree: TreeData, root_data_dummy: RootData) -> TreeData:
    """Provides a tree that has been reset with dummy root data."""
    # Note: reset_tree itself isn't JITted usually, so this is fine
    return reset_tree(initial_tree, root_data_dummy)

# Fixture for MCTSInput bundle
@pytest.fixture
def mcts_input_bundle(
    dummy_initial_net_state: dict,
    mcts_config: MCTSConfig # Gets parametrized num_simulations
) -> MCTSInput:
    dummy_observation = jnp.zeros(TEST_OBS_SHAPE, dtype=FDT)
    dummy_valid_mask = jnp.ones((TEST_NUM_ACTIONS,), dtype=jnp.bool_)
    return MCTSInput(
        initial_network_state=dummy_initial_net_state,
        root_observation=dummy_observation,
        root_valid_mask=dummy_valid_mask,
        mcts_config=mcts_config
    )

# --- Test Functions ---

# 1. Test run_mcts Basic Execution & Outputs
@pytest.mark.parametrize("num_simulations", [1, 8]) # Test different sim counts
def test_run_mcts_basic_execution(
    mcts_input_bundle: MCTSInput, # This fixture gets parametrized sims
    key: chex.PRNGKey,
    num_simulations: int # Receive parametrized value
):
    """Tests if run_mcts executes without errors and returns correct types/shapes."""

    # Ensure the config within the bundle matches the parametrized num_simulations
    # (This is slightly redundant due to fixture setup but makes intent clear)
    assert mcts_input_bundle.mcts_config.num_simulations == num_simulations

    # Call run_mcts with static args
    policy_probs, final_tree, final_net_state = run_mcts(
        mcts_input=mcts_input_bundle,
        key=key,
        network_apply_initial_fn=dummy_initial_fn, # Static dummy fn
        network_apply_recurrent_fn=dummy_recurrent_fn, # Static dummy fn
        hidden_size=TEST_HIDDEN_SIZE, # Static shape
        num_actions=TEST_NUM_ACTIONS, # Static shape
        max_nodes=TEST_MAX_NODES       # Static shape
    )

    # --- Assertions ---
    # Type checks (implicitly done by chex assertions)
    # Shape checks
    chex.assert_shape(policy_probs, (TEST_NUM_ACTIONS,))
    assert isinstance(final_tree, TreeData)
    assert isinstance(final_net_state, dict) # Or whatever type dummy_initial_net_state is

    # Policy properties
    assert jnp.all(policy_probs >= 0.0)
    chex.assert_trees_all_close(jnp.sum(policy_probs), 1.0, atol=1e-6)

    # Network state pass-through check
    chex.assert_trees_all_equal(final_net_state, mcts_input_bundle.initial_network_state)

    # Final tree basic checks
    assert final_tree.max_nodes == TEST_MAX_NODES
    # Root node should have been visited
    assert final_tree.node_visits[ROOT_INDEX] == num_simulations


# 2. Test run_mcts Visit Count Consistency
@pytest.mark.parametrize("num_simulations", [1, 5, 8]) # Test various sim counts
def test_run_mcts_visit_count(
    mcts_input_bundle: MCTSInput, # This fixture gets parametrized sims
    key: chex.PRNGKey,
    num_simulations: int # Receive parametrized value
):
    """Tests if the sum of root children visits equals the number of simulations."""
    assert mcts_input_bundle.mcts_config.num_simulations == num_simulations

    # Call run_mcts
    _, final_tree, _ = run_mcts(
        mcts_input=mcts_input_bundle, key=key,
        network_apply_initial_fn=dummy_initial_fn, network_apply_recurrent_fn=dummy_recurrent_fn,
        hidden_size=TEST_HIDDEN_SIZE, num_actions=TEST_NUM_ACTIONS, max_nodes=TEST_MAX_NODES
    )

    # --- Assertion ---
    # This directly tests the core issue previously observed
    root_children_visits_sum = jnp.sum(final_tree.children_visits[ROOT_INDEX])
    print(f"\nDebug: NumSims={num_simulations}, Root Visits={final_tree.children_visits[ROOT_INDEX]}, Sum={root_children_visits_sum}")
    assert root_children_visits_sum == num_simulations, "Sum of root children visits must equal num_simulations"

# 3. Test _select_leaf

def test_select_leaf_initial_state(reset_tree_state: TreeData, puct_config: PuctConfig, key: chex.PRNGKey):
    """Tests _select_leaf on a tree immediately after reset."""
    noisy_tree = add_dirichlet_noise(
        reset_tree_state,
        DirichletConfig(dirichlet_alpha=jnp.array(0.3, dtype=FDT), dirichlet_epsilon=jnp.array(0.25, dtype=FDT)), # Use keywords
        key
        )

    leaf_idx, action, path_nodes, path_actions, path_len = _select_leaf(noisy_tree, puct_config)

    # Expected behavior: Select from root, find an unvisited child immediately
    assert leaf_idx == ROOT_INDEX
    assert path_len == 0 # No steps taken down the tree yet
    # Action should be one of the valid actions (0 to NUM_ACTIONS-1)
    assert 0 <= action < TEST_NUM_ACTIONS
    # Path arrays should be empty (all UNVISITED) for path_len=0
    assert jnp.all(path_nodes[:path_len] == UNVISITED) # Check only relevant part
    assert jnp.all(path_actions[:path_len] == UNVISITED)

@pytest.fixture
def partially_expanded_tree(
        reset_tree_state: TreeData,
        key: chex.PRNGKey,
        dirichlet_config: DirichletConfig, # Added earlier
        backup_config_sp: BackConfig      # Add backup config fixture
    ) -> TreeData:
    """Creates a tree where root -> action 0 -> node 1 is expanded."""
    tree = reset_tree_state
    # Add noise first
    d = DirichletConfig(dirichlet_alpha=jnp.array(0.3, dtype=FDT), dirichlet_epsilon=jnp.array(0.25, dtype=FDT)) # Use keywords
    tree = add_dirichlet_noise(tree, d, key)

    # Manually prepare expansion data for node 1 (from root, action 0)
    exp_data = NodeExpansionData(
        parent_idx=ROOT_INDEX,
        action=IDT(0),
        reward=FDT(0.0),
        hidden_state=jnp.ones((TEST_HIDDEN_SIZE,), dtype=FDT) * 0.5, # Dummy state
        policy_logits=jnp.array([1.0, -1.0, 0.0, 0.5], dtype=FDT), # Dummy logits for node 1
        value=FDT(0.1) # Dummy value for node 1
    )
    # Expand node 1
    tree, _ = expand_node(tree, exp_data)

    # Manually backup a value to make Q(0,0) non-zero (optional, makes test more robust)
    # Let's backup the value of node 1 (0.1) to the root edge (0,0)
    path_data_backup = PathData(
        path_nodes=jnp.array([ROOT_INDEX] + [UNVISITED] * (TEST_MAX_NODES - 1), dtype=idt),
        path_actions=jnp.array([0] + [UNVISITED] * (TEST_MAX_NODES - 1), dtype=idt), # Action 0 taken
        path_length=jnp.array(1, dtype=idt),
        value_to_backup=jnp.array(0.1, dtype=fdt) # Value from node 1
    )
    tree = backup(tree, path_data_backup, backup_config_sp)

    # Verify setup (optional but good practice)
    assert tree.children_idx[ROOT_INDEX, 0] == 1 # Node 1 is child of root via action 0
    assert tree.next_node_index == 2
    # After backup, Q(0,0) should be non-zero (approx reward + discount*value = 0 + 0.99*0.1 = 0.099)
    # Visits N(0,0) should be 1
    assert tree.children_visits[ROOT_INDEX, 0] == 1
    assert tree.node_visits[ROOT_INDEX] == 1
    chex.assert_trees_all_close(tree.children_q_values[ROOT_INDEX, 0], 0.099, atol=1e-6)


    return tree

def test_select_leaf_partially_expanded(partially_expanded_tree: TreeData, puct_config: PuctConfig):
    """Tests _select_leaf on a tree with one node expanded."""
    tree = partially_expanded_tree

    leaf_idx, action, path_nodes, path_actions, path_len = _select_leaf(tree, puct_config)

    # Possible outcomes:
    # 1. Select action 0 again (now visited), traverse to node 1, select action from node 1.
    # 2. Select a different action (1, 2, or 3) from the root (node 0).

    print(f"\nDebug Select Leaf Expanded: leaf={leaf_idx}, action={action}, len={path_len}")
    if leaf_idx == ROOT_INDEX:
        # Outcome 2: Selected an unvisited action (1, 2, or 3) from the root
        assert path_len == 0
        assert action in [1, 2, 3]
    elif leaf_idx == 1:
        # Outcome 1: Selected action 0 (visited), traversed to node 1
        assert path_len == 1
        assert path_nodes[0] == ROOT_INDEX
        assert path_actions[0] == 0
        assert 0 <= action < TEST_NUM_ACTIONS # Selecting action from node 1
    else:
        pytest.fail(f"Unexpected leaf_idx returned: {leaf_idx}")


# 4. Test _simulation_step (Basic Check)

def test_simulation_step_basic(
    reset_tree_state: TreeData,
    dummy_initial_net_state: dict,
    key: chex.PRNGKey,
    simulation_step_config: SimulationStepConfig # Contains backup/puct configs
):
    """Tests one call to _simulation_step."""

    d = DirichletConfig(dirichlet_alpha=jnp.array(0.3, dtype=FDT), dirichlet_epsilon=jnp.array(0.25, dtype=FDT)) # Use keywords
    initial_tree = add_dirichlet_noise(reset_tree_state, d, key) # Add noise first
    initial_loop_state = SimulationLoopState(tree=initial_tree, network_state=dummy_initial_net_state)
    initial_carry = (initial_loop_state, key)
    sim_idx = 0

    # Call the step function
    final_carry = _simulation_step(
        sim_idx=sim_idx,
        loop_carry=initial_carry,
        network_apply_recurrent_fn=dummy_recurrent_fn, # Static dummy fn
        step_config=simulation_step_config # Dynamic config bundle
    )

    final_loop_state, final_key = final_carry
    final_tree = final_loop_state.tree
    final_net_state = final_loop_state.network_state

    # --- Assertions ---
    # Key should change
    assert not jnp.all(final_key == key)
    # Network state shouldn't change with dummy
    chex.assert_trees_all_equal(final_net_state, dummy_initial_net_state)
    # Tree should change
    assert final_tree is not initial_tree

    # Check specific tree changes:
    # 1. Expansion occurred
    assert final_tree.next_node_index == initial_tree.next_node_index + 1
    new_node_idx = initial_tree.next_node_index # Index of the newly added node
    parent_of_new = final_tree.parent_idx[new_node_idx]
    action_to_new = final_tree.action_from_parent[new_node_idx]
    assert parent_of_new != UNVISITED # Should have a parent
    assert final_tree.children_idx[parent_of_new, action_to_new] == new_node_idx

    # 2. Backup occurred (visits increased by 1 total at root)
    assert jnp.sum(final_tree.children_visits[ROOT_INDEX]) == 1
    assert final_tree.node_visits[ROOT_INDEX] == 1


# --- END OF FILE test_mcts.py ---
def test_backup_with_zero_path_length(
    reset_tree_state: TreeData, # Use fixture from test_mcts.py
    backup_config_sp: BackConfig # Use fixture from test_mcts.py
):
    """Tests if backup handles a path_length of 0 correctly (should do nothing)."""
    tree0 = reset_tree_state # Use the correct fixture

    # Use keywords for PathData
    zero_len_path_data = PathData(
        path_nodes=jnp.full((tree0.max_nodes,), UNVISITED, dtype=idt),
        path_actions=jnp.full((tree0.max_nodes,), UNVISITED, dtype=idt),
        path_length=jnp.array(0, dtype=idt),
        value_to_backup=jnp.array(0.99, dtype=fdt)
    )

    # Call backup
    tree1 = backup(tree0, zero_len_path_data, backup_config_sp) # Use correct fixture

    # Assert tree is unchanged
    chex.assert_trees_all_close(tree1, tree0)
    assert tree1.node_visits[ROOT_INDEX] == 0
    assert jnp.sum(tree1.children_visits[ROOT_INDEX]) == 0