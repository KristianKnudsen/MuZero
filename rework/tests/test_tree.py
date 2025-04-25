# test_tree_handler.py (Complete File - Replace Yours With This)
import jax
import jax.numpy as jnp
import chex
import pytest
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# Import configurations (NodeExpansionData updated)
from config import *

# Import tree handler components
from tree_handler import *

# Parameters
HIDDEN_SIZE = 16
MAX_NODES = 10
NUM_ACTIONS = 4

# --- Fixtures ---

@pytest.fixture
def tree_const() -> TreeStructureConfig:
    return TreeStructureConfig(
        hidden_size=HIDDEN_SIZE,
        max_nodes=MAX_NODES,
        num_actions=NUM_ACTIONS
    )

@pytest.fixture
def dummy_tree(tree_const: TreeStructureConfig) -> TreeData:
    return create_tree(tree_const)

@pytest.fixture
def dummy_root_data() -> RootData:
    # Mask: [1, 0, 1, 1] -> Action 1 is invalid
    return RootData(
        hidden_state=jnp.ones((HIDDEN_SIZE,), dtype=fdt) * 0.7,
        policy_logits=jnp.array([1.0, 2.0, -1.0, 0.5], dtype=fdt),
        value=jnp.array(0.5, dtype=fdt),
        valid_actions_mask=jnp.array([1, 0, 1, 1], dtype=idt)
    )

@pytest.fixture
def reset_dummy_tree(dummy_tree: TreeData, dummy_root_data: RootData) -> TreeData:
    """Provides a tree that has been reset with root data."""
    return reset_tree(dummy_tree, dummy_root_data)

@pytest.fixture
def dummy_dirichlet_config() -> DirichletConfig:
    """Provides a typical Dirichlet noise config."""
    return DirichletConfig(
        dirichlet_alpha=jnp.array(0.3, dtype=fdt),
        dirichlet_epsilon=jnp.array(0.25, dtype=fdt)
    )

@pytest.fixture
def key() -> chex.PRNGKey:
    """Provides a JAX PRNG key."""
    return jax.random.PRNGKey(123)

@pytest.fixture
def dummy_puct_config() -> PuctConfig:
    """Provides typical PUCT configuration constants."""
    return PuctConfig(
        c1=jnp.array(1.25, dtype=fdt),
        c2=jnp.array(19652.0, dtype=fdt)
    )

@pytest.fixture
def dummy_expansion_data() -> NodeExpansionData:
    """Provides data needed to expand a node (typically from root). NO MASK."""
    parent_idx = ROOT_INDEX
    action_taken = idt(0)
    reward = fdt(0.5)
    new_hidden_state = jnp.ones((HIDDEN_SIZE,), dtype=fdt) * 0.33
    new_policy_logits = jnp.array([-0.5, 1.5, 0.0, 0.8], dtype=fdt)
    new_value = fdt(0.7)

    return NodeExpansionData(
        parent_idx=parent_idx,
        action=action_taken,
        reward=reward,
        hidden_state=new_hidden_state,
        policy_logits=new_policy_logits,
        value=new_value,
    )

@pytest.fixture
def backup_config_single_player() -> BackConfig:
    """Config for backup: single player, discount 0.9"""
    return BackConfig(discount=jnp.array(0.9, dtype=fdt), two_player_game=False)

@pytest.fixture
def backup_config_two_player() -> BackConfig:
    """Config for backup: two player, discount 0.9"""
    return BackConfig(discount=jnp.array(0.9, dtype=fdt), two_player_game=True)

@pytest.fixture
def backup_request_data_len3() -> PathData:
    """Provides a typical BackupRequest for a path of length 3."""
    # Path: Root(0) -> Node 1 (via action 0) -> Node 2 (via action 1) -> LEAF/Terminal
    # Path arrays store the *parent* node and the action *taken from it*.
    path_nodes = jnp.array([0, 1, 2, -1, -1, -1, -1, -1, -1, -1], dtype=idt) # Padded
    path_actions = jnp.array([0, 1, 0, -1, -1, -1, -1, -1, -1, -1], dtype=idt) # Padded (action 0 from node 2 -> doesn't matter for update)
    path_length = jnp.array(3, dtype=idt)
    value_to_backup = jnp.array(0.8, dtype=fdt) # Value from leaf/terminal

    # Ensure arrays have the expected length based on MAX_NODES
    path_nodes = jnp.pad(path_nodes[:path_length], (0, MAX_NODES - path_length), constant_values=-1)
    path_actions = jnp.pad(path_actions[:path_length], (0, MAX_NODES - path_length), constant_values=-1)


    return PathData(
        path_nodes=path_nodes,
        path_actions=path_actions,
        path_length=path_length,
        value_to_backup=value_to_backup
    )

@pytest.fixture
def tree_for_backup(reset_dummy_tree: TreeData) -> TreeData:
    """ Provides a tree that has been reset, suitable for backup tests.
        We might need to manually set some values later if testing rewards.
    """
    # For basic tests, the reset tree is okay, Q values are 0/-inf, visits are 0.
    # Let's ensure the target nodes exist conceptually, even if not expanded.
    # The backup logic relies on path indices, not expanded state for non-existent nodes.
    return reset_dummy_tree

# --- Basic Tree Tests ---

def test_create_tree_shapes(dummy_tree: TreeData):
    chex.assert_shape(dummy_tree.node_visits, (MAX_NODES,))
    chex.assert_shape(dummy_tree.parent_idx, (MAX_NODES,))
    chex.assert_shape(dummy_tree.children_idx, (MAX_NODES, NUM_ACTIONS))
    chex.assert_shape(dummy_tree.children_prior, (MAX_NODES, NUM_ACTIONS))
    chex.assert_shape(dummy_tree.children_q_values, (MAX_NODES, NUM_ACTIONS))
    chex.assert_shape(dummy_tree.children_rewards, (MAX_NODES, NUM_ACTIONS))
    chex.assert_shape(dummy_tree.children_visits, (MAX_NODES, NUM_ACTIONS))
    chex.assert_shape(dummy_tree.hidden_states, (MAX_NODES, HIDDEN_SIZE))
    chex.assert_shape(dummy_tree.next_node_index, ()) # Check shape is ()
    chex.assert_trees_all_close(dummy_tree.node_visits, jnp.zeros((MAX_NODES,), dtype=idt))
    chex.assert_trees_all_close(dummy_tree.parent_idx, jnp.full((MAX_NODES,), NO_PARENT, dtype=idt))
    chex.assert_trees_all_close(dummy_tree.children_idx, jnp.full((MAX_NODES, NUM_ACTIONS), UNVISITED, dtype=idt))
    # Check initial value using [()]
    chex.assert_trees_all_close(dummy_tree.next_node_index[()], jnp.array(1, dtype=idt)[()])

def test_reset_tree_initializes_root(dummy_tree: TreeData, dummy_root_data: RootData):
    new_tree = reset_tree(dummy_tree, dummy_root_data)
    chex.assert_trees_all_close(new_tree.hidden_states[ROOT_INDEX], dummy_root_data.hidden_state)
    valid_mask_bool = dummy_root_data.valid_actions_mask.astype(bool)
    masked_logits = jnp.where(valid_mask_bool, dummy_root_data.policy_logits, -jnp.inf)
    expected_priors = jax.nn.softmax(masked_logits)
    chex.assert_trees_all_close(new_tree.children_prior[ROOT_INDEX], expected_priors)
    expected_q = jnp.where(valid_mask_bool, 0.0, -jnp.inf)
    chex.assert_trees_all_close(new_tree.children_q_values[ROOT_INDEX], expected_q)
    if MAX_NODES > 1:
      chex.assert_trees_all_close(new_tree.node_visits[1:], jnp.zeros((MAX_NODES-1,), dtype=idt))
      chex.assert_trees_all_close(new_tree.parent_idx[1:], jnp.full((MAX_NODES-1,), NO_PARENT, dtype=idt))
    # Check reset value using [()]
    chex.assert_trees_all_close(new_tree.next_node_index[()], jnp.array(1, dtype=idt)[()])


# --- Dirichlet Noise Tests ---

def test_add_dirichlet_noise_modifies_priors(
    reset_dummy_tree: TreeData,
    dummy_dirichlet_config: DirichletConfig,
    key: chex.PRNGKey
):
    original_priors = reset_dummy_tree.children_prior[ROOT_INDEX]
    noisy_tree = add_dirichlet_noise(reset_dummy_tree, dummy_dirichlet_config, key)
    new_priors = noisy_tree.children_prior[ROOT_INDEX]
    assert noisy_tree is not reset_dummy_tree
    assert not jnp.allclose(original_priors, new_priors, atol=1e-6)
    chex.assert_shape(new_priors, (NUM_ACTIONS,))
    chex.assert_shape(noisy_tree.children_prior, (MAX_NODES, NUM_ACTIONS))
    chex.assert_trees_all_close(noisy_tree.children_q_values, reset_dummy_tree.children_q_values)
    chex.assert_trees_all_close(noisy_tree.hidden_states, reset_dummy_tree.hidden_states)

def test_add_dirichlet_noise_one_epsilon_properties(
    reset_dummy_tree: TreeData,
    dummy_dirichlet_config: DirichletConfig,
    key: chex.PRNGKey,
    dummy_root_data: RootData
):
    config_one_epsilon = dummy_dirichlet_config.replace(
        dirichlet_epsilon=jnp.array(1.0, dtype=fdt)
    )
    original_priors = reset_dummy_tree.children_prior[ROOT_INDEX]
    noisy_tree = add_dirichlet_noise(reset_dummy_tree, config_one_epsilon, key)
    new_priors = noisy_tree.children_prior[ROOT_INDEX]
    assert not jnp.allclose(original_priors, new_priors, atol=1e-6)
    invalid_actions_mask = ~dummy_root_data.valid_actions_mask.astype(bool)
    chex.assert_trees_all_close(new_priors[invalid_actions_mask], 0.0, atol=1e-7)
    chex.assert_trees_all_close(jnp.sum(new_priors), 1.0, atol=1e-6)
    assert jnp.all(new_priors >= 0.0)

def test_add_dirichlet_noise_invalid_actions_zero(
    reset_dummy_tree: TreeData,
    dummy_dirichlet_config: DirichletConfig,
    key: chex.PRNGKey,
    dummy_root_data: RootData
):
    noisy_tree = add_dirichlet_noise(reset_dummy_tree, dummy_dirichlet_config, key)
    new_priors = noisy_tree.children_prior[ROOT_INDEX]
    invalid_actions_mask = ~dummy_root_data.valid_actions_mask.astype(bool)
    chex.assert_trees_all_close(new_priors[invalid_actions_mask], 0.0, atol=1e-7)

def test_add_dirichlet_noise_priors_sum_to_one(
    reset_dummy_tree: TreeData,
    dummy_dirichlet_config: DirichletConfig,
    key: chex.PRNGKey
):
    noisy_tree = add_dirichlet_noise(reset_dummy_tree, dummy_dirichlet_config, key)
    new_priors = noisy_tree.children_prior[ROOT_INDEX]
    chex.assert_trees_all_close(jnp.sum(new_priors), 1.0, atol=1e-6)


# --- Select Child Tests ---

def test_select_best_child_initial_state(
    reset_dummy_tree: TreeData,
    dummy_puct_config: PuctConfig
):
    selected_action = select_best_child(reset_dummy_tree, ROOT_INDEX, dummy_puct_config)
    assert selected_action == 0

def test_select_best_child_favor_q_value(
    reset_dummy_tree: TreeData,
    dummy_puct_config: PuctConfig
):
    parent_idx = ROOT_INDEX
    tree = reset_dummy_tree
    tree = tree.replace(node_visits=tree.node_visits.at[parent_idx].set(10))
    tree = tree.replace(children_visits=tree.children_visits.at[parent_idx].set(
        jnp.array([3, 0, 4, 2], dtype=idt)
    ))
    tree = tree.replace(children_q_values=tree.children_q_values.at[parent_idx].set(
        jnp.array([0.9, -jnp.inf, 0.1, 0.2], dtype=fdt)
    ))
    selected_action = select_best_child(tree, parent_idx, dummy_puct_config)
    assert selected_action == 0

def test_select_best_child_favor_exploration(
    reset_dummy_tree: TreeData,
    dummy_puct_config: PuctConfig
):
    parent_idx = ROOT_INDEX
    tree = reset_dummy_tree
    tree = tree.replace(node_visits=tree.node_visits.at[parent_idx].set(20))
    tree = tree.replace(children_visits=tree.children_visits.at[parent_idx].set(
        jnp.array([8, 0, 1, 10], dtype=idt)
    ))
    tree = tree.replace(children_q_values=tree.children_q_values.at[parent_idx].set(
        jnp.array([0.3, -jnp.inf, 0.1, 0.2], dtype=fdt)
    ))
    tree = tree.replace(children_prior=tree.children_prior.at[parent_idx].set(
        jnp.array([0.1, 0.0, 0.7, 0.2], dtype=fdt)
    ))
    selected_action = select_best_child(tree, parent_idx, dummy_puct_config)
    assert selected_action == 2

def test_select_best_child_ignores_invalid(
    reset_dummy_tree: TreeData,
    dummy_puct_config: PuctConfig
):
    parent_idx = ROOT_INDEX
    tree = reset_dummy_tree
    tree = tree.replace(node_visits=tree.node_visits.at[parent_idx].set(10))
    tree = tree.replace(children_visits=tree.children_visits.at[parent_idx].set(
        jnp.array([3, 1, 3, 3], dtype=idt)
    ))
    tree = tree.replace(children_prior=tree.children_prior.at[parent_idx].set(
        jnp.array([0.1, 0.8, 0.05, 0.05], dtype=fdt)
    ))
    selected_action = select_best_child(tree, parent_idx, dummy_puct_config)
    assert selected_action == 0

def test_select_best_child_tie_breaking(
    reset_dummy_tree: TreeData,
    dummy_puct_config: PuctConfig
):
    parent_idx = ROOT_INDEX
    tree = reset_dummy_tree
    tree = tree.replace(node_visits=tree.node_visits.at[parent_idx].set(5))
    tree = tree.replace(children_visits=tree.children_visits.at[parent_idx].set(
        jnp.array([2, 0, 2, 1], dtype=idt)
    ))
    tree = tree.replace(children_prior=tree.children_prior.at[parent_idx].set(
        jnp.array([0.4, 0.0, 0.4, 0.2], dtype=fdt)
    ))
    tree = tree.replace(children_q_values=tree.children_q_values.at[parent_idx].set(
        jnp.array([0.5, -jnp.inf, 0.5, 0.1], dtype=fdt)
    ))
    selected_action = select_best_child(tree, parent_idx, dummy_puct_config)
    assert selected_action == 0


# --- Expand Node Tests (Using [()] for next_node_index access) ---

def test_expand_node_updates_tree_correctly(
    reset_dummy_tree: TreeData,
    dummy_expansion_data: NodeExpansionData
):
    """Tests the main logic of expanding a node."""
    tree = reset_dummy_tree
    expansion_data = dummy_expansion_data

    # Use [()] to access the scalar value <<< CORRECTED
    original_next_node_index = tree.next_node_index[()]
    assert original_next_node_index == 1

    updated_tree, returned_value = expand_node(tree, expansion_data)

    new_node_idx = original_next_node_index
    parent_idx = expansion_data.parent_idx
    action = expansion_data.action

    chex.assert_trees_all_close(returned_value, expansion_data.value.astype(fdt))
    assert updated_tree is not tree

    # Use [()] to access the scalar value <<< CORRECTED
    chex.assert_trees_all_close(updated_tree.next_node_index[()], original_next_node_index + 1)

    chex.assert_trees_all_close(updated_tree.children_idx[parent_idx, action], new_node_idx)
    chex.assert_trees_all_close(updated_tree.children_rewards[parent_idx, action], expansion_data.reward)
    chex.assert_trees_all_close(updated_tree.node_visits[new_node_idx], 0)
    chex.assert_trees_all_close(updated_tree.parent_idx[new_node_idx], parent_idx)
    chex.assert_trees_all_close(updated_tree.action_from_parent[new_node_idx], action)
    chex.assert_trees_all_close(updated_tree.hidden_states[new_node_idx], expansion_data.hidden_state)
    chex.assert_trees_all_close(
        updated_tree.children_idx[new_node_idx, :],
        jnp.full((NUM_ACTIONS,), UNVISITED, dtype=idt)
    )
    chex.assert_trees_all_close(
        updated_tree.children_visits[new_node_idx, :],
        jnp.zeros((NUM_ACTIONS,), dtype=idt)
    )
    chex.assert_trees_all_close(
        updated_tree.children_rewards[new_node_idx, :],
        jnp.zeros((NUM_ACTIONS,), dtype=fdt)
    )
    expected_priors = jax.nn.softmax(expansion_data.policy_logits)
    chex.assert_trees_all_close(
        updated_tree.children_prior[new_node_idx, :],
        expected_priors,
        atol=1e-6
    )
    expected_q = jnp.zeros(NUM_ACTIONS, dtype=fdt)
    chex.assert_trees_all_close(
        updated_tree.children_q_values[new_node_idx, :],
        expected_q
    )

def test_expand_node_multiple_expansions(
    reset_dummy_tree: TreeData,
    dummy_expansion_data: NodeExpansionData
):
    """Tests that expanding multiple times uses sequential indices."""
    tree = reset_dummy_tree
    exp_data1 = dummy_expansion_data # Root(0) -> Node 1 (via action 0)

    tree, val1 = expand_node(tree, exp_data1)
    # Use [()] to access the scalar value <<< CORRECTED
    assert tree.next_node_index[()] == 2

    exp_data2 = dummy_expansion_data.replace(
        action = idt(2),
        reward = fdt(-0.1),
        hidden_state = jnp.ones((HIDDEN_SIZE,), dtype=fdt) * 0.55,
        policy_logits = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=fdt),
        value = fdt(0.2),
    )

    tree, val2 = expand_node(tree, exp_data2)

    chex.assert_trees_all_close(val2, exp_data2.value.astype(fdt))
    # Use [()] to access the scalar value <<< CORRECTED
    assert tree.next_node_index[()] == 3
    assert tree.children_idx[ROOT_INDEX, exp_data2.action] == 2
    assert tree.parent_idx[2] == ROOT_INDEX
    assert tree.action_from_parent[2] == exp_data2.action

    expected_priors = jax.nn.softmax(exp_data2.policy_logits)
    chex.assert_trees_all_close(tree.children_prior[2], expected_priors, atol=1e-6)
    expected_q = jnp.zeros(NUM_ACTIONS, dtype=fdt)
    chex.assert_trees_all_close(tree.children_q_values[2], expected_q)


def test_expand_node_from_non_root(
     reset_dummy_tree: TreeData,
     dummy_expansion_data: NodeExpansionData # Use this for the first expansion
):
    """Tests expanding a node that is not the root."""
    tree = reset_dummy_tree
    exp_data_root_to_1 = dummy_expansion_data # Root(0) -> Node 1 (via action 0)

    tree, _ = expand_node(tree, exp_data_root_to_1)
    node1_idx = 1
    # Use [()] to access the scalar value <<< CORRECTED
    assert tree.next_node_index[()] == 2

    exp_data_1_to_2 = NodeExpansionData(
        parent_idx=node1_idx,
        action=idt(1),
        reward=fdt(1.0),
        hidden_state=jnp.ones((HIDDEN_SIZE,), dtype=fdt) * 0.99,
        policy_logits=jnp.array([-1.0, -2.0, -3.0, -4.0], dtype=fdt),
        value=fdt(-0.5),
    )

    tree, val_node2 = expand_node(tree, exp_data_1_to_2)
    node2_idx = 2

    chex.assert_trees_all_close(val_node2, exp_data_1_to_2.value.astype(fdt))
    # Use [()] to access the scalar value <<< CORRECTED
    assert tree.next_node_index[()] == 3
    assert tree.children_idx[node1_idx, exp_data_1_to_2.action] == node2_idx
    chex.assert_trees_all_close(tree.children_rewards[node1_idx, exp_data_1_to_2.action], exp_data_1_to_2.reward)
    assert tree.parent_idx[node2_idx] == node1_idx
    assert tree.action_from_parent[node2_idx] == exp_data_1_to_2.action
    chex.assert_trees_all_close(tree.hidden_states[node2_idx], exp_data_1_to_2.hidden_state)

    expected_q = jnp.zeros(NUM_ACTIONS, dtype=fdt)
    chex.assert_trees_all_close(tree.children_q_values[node2_idx], expected_q)

def test_backup_visits_increment(
    tree_for_backup: TreeData,
    backup_request_data_len3: PathData,
    backup_config_single_player: BackConfig # Config doesn't affect visits
):
    """Tests that node_visits and children_visits are incremented correctly."""
    tree_in = tree_for_backup
    request = backup_request_data_len3
    config = backup_config_single_player

    # Get expected path nodes/actions from request
    path_len = int(request.path_length) # Convert JAX array scalar to Python int
    nodes_on_path = request.path_nodes[:path_len] # [0, 1, 2]
    actions_on_path = request.path_actions[:path_len] # [0, 1, 0]

    # --- Act ---
    tree_out = backup(tree_in, request, config)

    # --- Assert ---
    # Check visits incremented along the path
    for i in range(path_len):
        node_idx = nodes_on_path[i]
        action_idx = actions_on_path[i]
        # Check parent node visit count
        assert tree_out.node_visits[node_idx] == tree_in.node_visits[node_idx] + 1
        # Check child edge visit count
        assert tree_out.children_visits[node_idx, action_idx] == tree_in.children_visits[node_idx, action_idx] + 1

    # Check that other visits remain 0 (for nodes/actions not on the path)
    # Note: This is a simplified check assuming initial visits are 0
    total_visits_added = path_len
    assert jnp.sum(tree_out.node_visits) == total_visits_added
    assert jnp.sum(tree_out.children_visits) == total_visits_added


def test_backup_q_values_single_player(
    tree_for_backup: TreeData,
    backup_request_data_len3: PathData,
    backup_config_single_player: BackConfig
):
    """Tests Q-value updates for a single-player game (no negation)."""
    tree_in = tree_for_backup
    request = backup_request_data_len3
    config = backup_config_single_player
    discount = float(config.discount) # Convert for Python math
    val_init = float(request.value_to_backup) # Convert for Python math

    # --- Expected Q Calculations (Manual) ---
    # Path: 0 --(a=0)--> 1 --(a=1)--> 2 --(a=0)--> Leaf/Terminal (Val=0.8)
    # Backup steps (reverse):
    # 1. Update Q(2, 0): Parent=2, Action=0.
    #    - n_old=0, q_old=0. reward=0. val_from_child=val_init=0.8
    #    - propagated_value = 1.0 * val_from_child = 0.8
    #    - target = r + discount * propagated_value = 0 + 0.9 * 0.8 = 0.72
    #    - q_new = (0*0 + 0.72) / 1 = 0.72
    #    - value_to_pass_up = 0.72
    expected_q_2_0 = 0.72
    # 2. Update Q(1, 1): Parent=1, Action=1.
    #    - n_old=0, q_old=0. reward=0. val_from_child=0.72 (passed up)
    #    - propagated_value = 1.0 * val_from_child = 0.72
    #    - target = r + discount * propagated_value = 0 + 0.9 * 0.72 = 0.648
    #    - q_new = (0*0 + 0.648) / 1 = 0.648
    #    - value_to_pass_up = 0.648
    expected_q_1_1 = 0.648
    # 3. Update Q(0, 0): Parent=0, Action=0.
    #    - n_old=0, q_old=0 (Root node init). reward=0. val_from_child=0.648 (passed up)
    #    - propagated_value = 1.0 * val_from_child = 0.648
    #    - target = r + discount * propagated_value = 0 + 0.9 * 0.648 = 0.5832
    #    - q_new = (0*0 + 0.5832) / 1 = 0.5832
    #    - value_to_pass_up = 0.5832
    expected_q_0_0 = 0.5832

    # --- Act ---
    tree_out = backup(tree_in, request, config)

    # --- Assert ---
    chex.assert_trees_all_close(tree_out.children_q_values[2, 0], expected_q_2_0, atol=1e-6)
    chex.assert_trees_all_close(tree_out.children_q_values[1, 1], expected_q_1_1, atol=1e-6)
    chex.assert_trees_all_close(tree_out.children_q_values[0, 0], expected_q_0_0, atol=1e-6)
    # Check other Q values on path remain 0 / -inf (they weren't visited)
    assert tree_out.children_q_values[0, 2] == tree_in.children_q_values[0, 2] # Example check


def test_backup_q_values_two_player(
    tree_for_backup: TreeData,
    backup_request_data_len3: PathData,
    backup_config_two_player: BackConfig
):
    """Tests Q-value updates for a two-player game (with negation)."""
    tree_in = tree_for_backup
    request = backup_request_data_len3
    config = backup_config_two_player
    discount = float(config.discount)
    val_init = float(request.value_to_backup)

    # --- Expected Q Calculations (Manual) ---
    # Path: 0 --(a=0)--> 1 --(a=1)--> 2 --(a=0)--> Leaf/Terminal (Val=0.8)
    # Backup steps (reverse):
    # 1. Update Q(2, 0): Parent=2, Action=0.
    #    - n_old=0, q_old=0. reward=0. val_from_child=val_init=0.8
    #    - propagated_value = -1.0 * val_from_child = -0.8
    #    - target = r + discount * propagated_value = 0 + 0.9 * (-0.8) = -0.72
    #    - q_new = (-0.72) / 1 = -0.72
    #    - value_to_pass_up = -0.72
    expected_q_2_0 = -0.72
    # 2. Update Q(1, 1): Parent=1, Action=1.
    #    - n_old=0, q_old=0. reward=0. val_from_child = -0.72 (passed up)
    #    - propagated_value = -1.0 * val_from_child = 0.72
    #    - target = r + discount * propagated_value = 0 + 0.9 * 0.72 = 0.648
    #    - q_new = (0.648) / 1 = 0.648
    #    - value_to_pass_up = 0.648
    expected_q_1_1 = 0.648
    # 3. Update Q(0, 0): Parent=0, Action=0.
    #    - n_old=0, q_old=0. reward=0. val_from_child = 0.648 (passed up)
    #    - propagated_value = -1.0 * val_from_child = -0.648
    #    - target = r + discount * propagated_value = 0 + 0.9 * (-0.648) = -0.5832
    #    - q_new = (-0.5832) / 1 = -0.5832
    #    - value_to_pass_up = -0.5832
    expected_q_0_0 = -0.5832

    # --- Act ---
    tree_out = backup(tree_in, request, config)

    # --- Assert ---
    chex.assert_trees_all_close(tree_out.children_q_values[2, 0], expected_q_2_0, atol=1e-6)
    chex.assert_trees_all_close(tree_out.children_q_values[1, 1], expected_q_1_1, atol=1e-6)
    chex.assert_trees_all_close(tree_out.children_q_values[0, 0], expected_q_0_0, atol=1e-6)

def test_backup_multiple_simulations(
    tree_for_backup: TreeData,
    backup_request_data_len3: PathData, # First simulation
    backup_config_two_player: BackConfig
):
    """Tests averaging of Q-values over multiple backups."""
    tree1 = tree_for_backup
    req1 = backup_request_data_len3 # path [0,1,2], actions [0,1,0], value 0.8
    config = backup_config_two_player
    discount = float(config.discount)

    # --- First Backup ---
    tree2 = backup(tree1, req1, config)
    # Expected from previous test: Q(0,0)=-0.5832, Q(1,1)=0.648, Q(2,0)=-0.72
    # Visits N(0,0)=1, N(1,1)=1, N(2,0)=1

    # --- Second Backup Data ---
    # Same path, different value
    req2 = req1.replace(value_to_backup=jnp.array(-0.4, dtype=fdt)) # value -0.4
    val_init2 = -0.4

    # --- Expected Q Calcs for Second Backup (targets only) ---
    # 1. Target Q(2, 0): r=0, val_child=-0.4. prop = -1*(-0.4) = 0.4. target = 0 + 0.9 * 0.4 = 0.36
    target2_q_2_0 = 0.36
    # 2. Target Q(1, 1): r=0, val_child=0.36. prop = -1*(0.36) = -0.36. target = 0 + 0.9 * (-0.36) = -0.324
    target2_q_1_1 = -0.324
    # 3. Target Q(0, 0): r=0, val_child=-0.324. prop = -1*(-0.324) = 0.324. target = 0 + 0.9 * 0.324 = 0.2916
    target2_q_0_0 = 0.2916

    # --- Expected Final Q-Values (Averaged) ---
    # Q_final = (Q_old * N_old + target_new) / (N_old + 1)
    # Q(2,0)_final = ((-0.72)*1 + 0.36) / 2 = -0.36 / 2 = -0.18
    # Q(1,1)_final = ((0.648)*1 + (-0.324)) / 2 = 0.324 / 2 = 0.162
    # Q(0,0)_final = ((-0.5832)*1 + 0.2916) / 2 = -0.2916 / 2 = -0.1458
    expected_final_q_2_0 = -0.18
    expected_final_q_1_1 = 0.162
    expected_final_q_0_0 = -0.1458

    # --- Act (Second Backup) ---
    tree3 = backup(tree2, req2, config)

    # --- Assert Final State ---
    # Check visits are now 2 along the path
    assert tree3.node_visits[0] == 2
    assert tree3.node_visits[1] == 2
    assert tree3.node_visits[2] == 2
    assert tree3.children_visits[0, 0] == 2
    assert tree3.children_visits[1, 1] == 2
    assert tree3.children_visits[2, 0] == 2

    # Check final Q values
    chex.assert_trees_all_close(tree3.children_q_values[2, 0], expected_final_q_2_0, atol=1e-6)
    chex.assert_trees_all_close(tree3.children_q_values[1, 1], expected_final_q_1_1, atol=1e-6)
    chex.assert_trees_all_close(tree3.children_q_values[0, 0], expected_final_q_0_0, atol=1e-6)


    # test_tree_handler.py

# Add this new test function temporarily
def test_scan_carry_update(dummy_tree):
    """Directly tests if lax.scan updates the TreeData carry."""
    tree_in = dummy_tree
    assert tree_in.node_visits[0] == 0 # Verify initial state

    def simple_scan_step(carry_tree, x):
        # Attempt to update node_visits at index 'x'
        idx_to_update = x
        updated_visits = carry_tree.node_visits.at[idx_to_update].set(999)
        # Create a new tree with the updated visits
        next_tree = carry_tree.replace(node_visits=updated_visits)
        # Return the updated tree as the carry, no scan output needed
        return next_tree, None

    # Indices to update (e.g., 0, 1, 2)
    indices = jnp.array([0, 1, 2], dtype=IDT)

    # Run the scan
    tree_out, _ = jax.lax.scan(simple_scan_step, tree_in, indices)

    # Check if the updates persisted
    print("Node visits after scan:", tree_out.node_visits) # Add print for debugging
    assert tree_out.node_visits[0] == 999
    assert tree_out.node_visits[1] == 999
    assert tree_out.node_visits[2] == 999
    assert tree_out.node_visits[3] == 0 # Check others are unchanged


TEST_MAX_NODES = 10
TEST_NUM_ACTIONS = 4 # Make sure this matches your setup

@pytest.fixture
def simple_path_data_template() -> PathData:
    """Provides a template for PathData, easy to modify action/value."""
    return PathData(
        # Path starts at root, length 1. Padded to MAX_NODES.
        path_nodes=jnp.array([ROOT_INDEX] + [UNVISITED] * (TEST_MAX_NODES - 1), dtype=idt),
        # Action will be filled in per test case. Padded.
        path_actions=jnp.full((TEST_MAX_NODES,), UNVISITED, dtype=idt),
        path_length=jnp.array(1, dtype=idt),
        value_to_backup=jnp.array(0.5, dtype=fdt) # Default value
    )

# --- New Test Function ---

@pytest.mark.parametrize(
    "backup_config_fixture",
    ["backup_config_single_player", "backup_config_two_player"]
)
@pytest.mark.parametrize(
    "action1, action2",
    [(0, 1), (2, 2)] # Test different actions and same action twice
)
def test_backup_root_visit_increment_rate(
    reset_dummy_tree: TreeData, # Tree after root init
    simple_path_data_template: PathData,
    action1: int,
    action2: int,
    backup_config_fixture: str, # Fixture name as string
    request # Pytest mechanism to request fixtures by name
):
    """
    Tests if backup correctly increments root visits by exactly 1 per call,
    specifically checking the first two calls originating from the root.
    This targets the observed "2 sims for 1 visit" issue.
    """
    # --- Get Fixtures ---
    tree0 = reset_dummy_tree
    # Request the backup config fixture by its string name
    backup_config: BackConfig = request.getfixturevalue(backup_config_fixture)

    # Ensure tree max_nodes matches test constant if needed for path padding
    # (This depends on how simple_path_data_template is created)
    # assert tree0.max_nodes == TEST_MAX_NODES

    # --- Initial State Checks ---
    assert tree0.node_visits[ROOT_INDEX] == 0
    chex.assert_trees_all_close(tree0.children_visits[ROOT_INDEX],
                                jnp.zeros(TEST_NUM_ACTIONS, dtype=idt))
    assert jnp.sum(tree0.children_visits[ROOT_INDEX]) == 0

    # --- Simulation 1 ---
    path_data1 = simple_path_data_template.replace(
        path_actions=simple_path_data_template.path_actions.at[0].set(action1),
        value_to_backup=jnp.array(0.5, dtype=fdt) # Example value
    )
    tree1 = backup(tree0, path_data1, backup_config)

    # --- Assertions after 1st Backup (Correct Behavior = 1 total visit) ---
    expected_visits1 = jnp.zeros(TEST_NUM_ACTIONS, dtype=idt).at[action1].set(1)
    print(f"\nDebug (Sim 1): Action={action1}")
    print(f"Visits after 1 backup: {tree1.children_visits[ROOT_INDEX]}")
    print(f"Expected visits after 1: {expected_visits1}")

    # Check the specific action visit
    chex.assert_trees_all_close(tree1.children_visits[ROOT_INDEX], expected_visits1)
    # Check the total visits at the root node itself
    assert tree1.node_visits[ROOT_INDEX] == 1, "Root node visit count should be 1 after first backup"
    # Check the sum of children visits
    assert jnp.sum(tree1.children_visits[ROOT_INDEX]) == 1, "Sum of root children visits should be 1 after first backup"


    # --- Simulation 2 ---
    path_data2 = simple_path_data_template.replace(
        path_actions=simple_path_data_template.path_actions.at[0].set(action2),
        value_to_backup=jnp.array(-0.2, dtype=fdt) # Different value example
    )
    # IMPORTANT: Use the result of the first backup as input for the second
    tree2 = backup(tree1, path_data2, backup_config)

    # --- Assertions after 2nd Backup (Correct Behavior = 2 total visits) ---
    expected_visits2 = expected_visits1.at[action2].add(1) # Increment visit for action2
    print(f"\nDebug (Sim 2): Action={action2}")
    print(f"Visits after 2 backups: {tree2.children_visits[ROOT_INDEX]}")
    print(f"Expected visits after 2: {expected_visits2}")

    # Check the specific action visits
    chex.assert_trees_all_close(tree2.children_visits[ROOT_INDEX], expected_visits2)
     # Check the total visits at the root node itself
    assert tree2.node_visits[ROOT_INDEX] == 2, "Root node visit count should be 2 after second backup"
   # Check the sum of children visits
    assert jnp.sum(tree2.children_visits[ROOT_INDEX]) == 2, "Sum of root children visits should be 2 after second backup"

def test_backup_with_zero_path_length(
    reset_dummy_tree: TreeData,            # Fixture from test_tree.py
    backup_config_single_player: BackConfig # Fixture from test_tree.py
):

    tree0 = reset_dummy_tree
    max_nodes_from_tree = tree0.max_nodes # Get size from fixture tree

    # --- Initial State Checks ---
    assert tree0.node_visits[ROOT_INDEX] == 0
    assert jnp.sum(tree0.children_visits[ROOT_INDEX]) == 0

    # --- Create PathData with length 0 using keywords ---
    zero_len_path_data = PathData(
        path_nodes=jnp.full((max_nodes_from_tree,), UNVISITED, dtype=idt),
        path_actions=jnp.full((max_nodes_from_tree,), UNVISITED, dtype=idt),
        path_length=jnp.array(0, dtype=idt), # Explicitly zero length
        value_to_backup=jnp.array(0.99, dtype=fdt) # Value is irrelevant here
    )

    # --- Call backup ---
    tree1 = backup(tree0, zero_len_path_data, backup_config_single_player)

    # --- Assert tree is unchanged ---
    # Check the whole tree structure for equality (uses default tolerances)
    chex.assert_trees_all_close(tree1, tree0)

    # Explicitly check root visits again to be certain
    assert tree1.node_visits[ROOT_INDEX] == 0, "Root node visits should remain 0 for path_length=0"
    assert jnp.sum(tree1.children_visits[ROOT_INDEX]) == 0, "Sum of root children visits should remain 0 for path_length=0"