# test_tree_handler.py (Complete File - Replace Yours With This)
import jax
import jax.numpy as jnp
import chex
import pytest

# Import configurations (NodeExpansionData updated)
from config import (
    TreeStructureConfig,
    SearchConfig,       # Keep if other tests might need it
    DirichletConfig,
    PuctConfig,
    RootData,           # RootData still has mask for reset_tree
    NodeExpansionData   # Now without mask
)

# Import tree handler components
from tree_handler import (
    create_tree,
    reset_tree,
    add_dirichlet_noise,
    select_best_child,
    expand_node,        # Import the function to test
    TreeData,
    ROOT_INDEX,         # Import constants
    NO_PARENT,
    UNVISITED,
    fdt,                # Import type aliases
    idt
)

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