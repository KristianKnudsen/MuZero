import jax
import jax.numpy as jnp
from config import (
    TreeStructureConfig, 
    SearchConfig, 
    DirichletConfig, 
    PuctConfig,
    RootData,
    NodeExpansionData,
    IDT,
    FDT
    )
import chex 
from dataclasses import field

ROOT_INDEX: int = 0
NO_PARENT: int = -1
UNVISITED: int = -1

idt = IDT
fdt = FDT
    
@chex.dataclass(frozen=True) 
class TreeData():
    """Holds the state of the MCTS tree search."""
    node_visits: chex.Array          # (max_nodes)
    parent_idx: chex.Array           # (max_nodes)
    action_from_parent: chex.Array   # (max_nodes)
    children_idx: chex.Array         # (max_nodes, num_actions)
    children_prior: chex.Array       # (max_nodes, num_actions)
    children_q_values: chex.Array    # (max_nodes, num_actions)
    children_rewards: chex.Array     # (max_nodes, num_actions)
    children_visits: chex.Array      # (max_nodes, num_actions)
    hidden_states: chex.Array        # (max_nodes, hidden_size)
    next_node_index: chex.Array      # () scalar array

    @property
    def max_nodes(self) -> int:
        chex.assert_rank(self.node_visits, 1)
        return int(self.node_visits.shape[0]) 
    
    @property
    def num_actions(self) -> int:
        chex.assert_rank(self.children_idx, 2)
        return int(self.children_idx.shape[1])
    
    @property
    def hidden_size(self) -> int:
        chex.assert_rank(self.hidden_states, 2)
        return int(self.hidden_states.shape[1])

def create_tree(tconfig: TreeStructureConfig) -> TreeData:
    """Creates the initial TreeData structure with pre-allocated arrays."""
    hidden_size = tconfig.hidden_size
    max_nodes = tconfig.max_nodes
    num_actions = tconfig.num_actions
    
    return TreeData(
        node_visits=jnp.zeros((max_nodes,), dtype=idt),
        parent_idx=jnp.full((max_nodes,), NO_PARENT, dtype=idt),
        action_from_parent=jnp.full((max_nodes,), UNVISITED, dtype=idt),
        children_idx=jnp.full((max_nodes, num_actions), UNVISITED, dtype=idt),
        children_prior=jnp.zeros((max_nodes, num_actions), dtype=fdt),
        children_q_values=jnp.zeros((max_nodes, num_actions), dtype=fdt),
        children_rewards=jnp.zeros((max_nodes, num_actions), dtype=fdt),
        children_visits=jnp.zeros((max_nodes, num_actions), dtype=idt),
        hidden_states=jnp.zeros((max_nodes, hidden_size), dtype=fdt),
        next_node_index=jnp.array(1, dtype=idt)
    )

@jax.jit
def reset_tree(existing_tree: TreeData, root_data: RootData) -> TreeData:
    num_actions = existing_tree.num_actions 

    masked_logits = jnp.where(root_data.valid_actions_mask,
                             root_data.policy_logits,
                             -jnp.inf)
    root_priors = jax.nn.softmax(masked_logits)

    initial_q = jnp.full(num_actions, -jnp.inf, dtype=fdt)
    initial_q = jnp.where(root_data.valid_actions_mask, 0.0, initial_q)

    new_node_visits = jnp.zeros_like(existing_tree.node_visits)
    new_parent_idx = jnp.full_like(existing_tree.parent_idx, NO_PARENT)
    new_action_from_parent = jnp.full_like(existing_tree.action_from_parent, UNVISITED)
    new_children_idx = jnp.full_like(existing_tree.children_idx, UNVISITED)
    new_children_prior = jnp.zeros_like(existing_tree.children_prior)
    new_children_q_values = jnp.zeros_like(existing_tree.children_q_values)
    new_children_rewards = jnp.zeros_like(existing_tree.children_rewards)
    new_children_visits = jnp.zeros_like(existing_tree.children_visits)
    new_hidden_states = jnp.zeros_like(existing_tree.hidden_states)
    new_next_node_index = jnp.array(1, dtype=idt)

    new_hidden_states = new_hidden_states.at[ROOT_INDEX].set(root_data.hidden_state)
    new_children_prior = new_children_prior.at[ROOT_INDEX].set(root_priors)
    new_children_q_values = new_children_q_values.at[ROOT_INDEX].set(initial_q)

    return existing_tree.replace(
        node_visits=new_node_visits,
        parent_idx=new_parent_idx,
        action_from_parent=new_action_from_parent,
        children_idx=new_children_idx,
        children_prior=new_children_prior,
        children_q_values=new_children_q_values,
        children_rewards=new_children_rewards,
        children_visits=new_children_visits,
        hidden_states=new_hidden_states,
        next_node_index=new_next_node_index,
    )

@jax.jit
def add_dirichlet_noise(tree: TreeData, config: DirichletConfig, rng: chex.PRNGKey) -> TreeData:
    num_actions = tree.num_actions
    root_priors = tree.children_prior[ROOT_INDEX]
    
    valid_actions_mask = tree.children_q_values[ROOT_INDEX] > -jnp.inf 
    
    alpha_val = jnp.asarray(config.dirichlet_alpha, dtype=fdt) 
    alpha_vec = jnp.full((num_actions,), alpha_val, dtype=fdt)
    
    noise = jax.random.dirichlet(rng, alpha=alpha_vec, dtype=fdt) #

    epsilon_val = jnp.asarray(config.dirichlet_epsilon, dtype=fdt)

    noisy_priors = (
        (1.0 - epsilon_val) * root_priors +
        epsilon_val * noise
    )
    masked_noisy_priors = jnp.where(valid_actions_mask, noisy_priors, 0.0)
    
    total_prob = jnp.sum(masked_noisy_priors)
    normalized_noisy_priors = masked_noisy_priors / jnp.maximum(total_prob, jnp.finfo(fdt).tiny) 
    new_children_prior = tree.children_prior.at[ROOT_INDEX].set(normalized_noisy_priors)
    
    return tree.replace(children_prior=new_children_prior)

@jax.jit
def select_best_child(tree: TreeData, parent_idx: idt, config: PuctConfig) -> idt:
    parent_node_visits = tree.node_visits[parent_idx]
    children_q_values = tree.children_q_values[parent_idx]
    children_priors = tree.children_prior[parent_idx]
    children_visits = tree.children_visits[parent_idx]

    parent_total_visits_f = parent_node_visits.astype(fdt)
    children_visits_f = children_visits.astype(fdt)

    pb_c = jnp.log(
        (parent_total_visits_f + config.c2 + 1.0) / config.c2
    ) + config.c1

    exploration_bonus = children_priors * (jnp.sqrt(parent_total_visits_f) /
                                           (1.0 + children_visits_f))

    u_values = pb_c * exploration_bonus
    puct_scores = children_q_values + u_values
    valid_actions_mask = children_q_values > -jnp.inf
    final_scores = jnp.where(valid_actions_mask, puct_scores, -jnp.inf)

    best_action = jnp.argmax(final_scores)
    return best_action.astype(idt)

@jax.jit
def expand_node(tree: TreeData, expansion_data: NodeExpansionData) -> tuple[TreeData, fdt]:
    """
    Expands a new node in the MCTS tree based on network predictions.

    Updates the tree state to include the new node and its associated data,
    and links it to the parent node.

    Args:
        tree: The current MCTS tree data.
        expansion_data: A dataclass containing all necessary information for expansion:
            - parent_idx: Index of the node being expanded.
            - action: Action taken from the parent to reach this new node.
            - reward: Immediate reward for the transition (parent -> new_node).
            - hidden_state: Network's hidden state prediction for the new node.
            - policy_logits: Network's policy logits for the new node.
            - value: Network's value prediction for the new node.
            - valid_actions_mask: Mask of valid actions from the new node.

    Returns:
        A tuple containing:
            - updated_tree: The modified TreeData structure.
            - value: The predicted value (scalar float) of the newly expanded node,
                     used for backup.
    """
    parent_idx = expansion_data.parent_idx
    action = expansion_data.action
    reward = expansion_data.reward
    new_hidden_state = expansion_data.hidden_state
    policy_logits = expansion_data.policy_logits
    value = expansion_data.value.astype(fdt)

    num_actions = tree.num_actions
    max_nodes = tree.max_nodes # Get max_nodes from tree property

    new_node_idx = tree.next_node_index

    # --- Check if tree is full (optional but recommended) ---
    # Note: JAX JIT doesn't easily support raising errors based on runtime values.
    # A common pattern is to return an invalid state or rely on downstream checks.
    # Here, we'll proceed, but be aware that exceeding max_nodes silently overwrites.
    # You could add a check outside the JITted function before calling expand_node.
    # is_full = new_node_idx >= max_nodes
    # Assertions are often removed by JIT, so they might not work as expected here.
    # chex.assert_tree_lt(new_node_idx, max_nodes, msg="Tree is full, cannot expand.")
    
    new_node_priors = jax.nn.softmax(policy_logits)

    # Initialize all Q-values to 0.0
    new_node_initial_q = jnp.zeros(num_actions, dtype=fdt)

    node_visits = tree.node_visits
    parent_indices = tree.parent_idx
    actions_from_parents = tree.action_from_parent
    children_indices = tree.children_idx
    children_priors = tree.children_prior
    children_q_values = tree.children_q_values
    children_rewards = tree.children_rewards
    children_visits = tree.children_visits
    hidden_states = tree.hidden_states

    children_indices = children_indices.at[parent_idx, action].set(new_node_idx)
    children_rewards = children_rewards.at[parent_idx, action].set(reward)

    node_visits = node_visits.at[new_node_idx].set(0)
    parent_indices = parent_indices.at[new_node_idx].set(parent_idx)
    actions_from_parents = actions_from_parents.at[new_node_idx].set(action)
    hidden_states = hidden_states.at[new_node_idx].set(new_hidden_state)

    children_indices = children_indices.at[new_node_idx, :].set(UNVISITED)
    children_priors = children_priors.at[new_node_idx, :].set(new_node_priors)
    children_q_values = children_q_values.at[new_node_idx, :].set(new_node_initial_q)
    children_rewards = children_rewards.at[new_node_idx, :].set(0.0)
    children_visits = children_visits.at[new_node_idx, :].set(0)

    next_node_index = tree.next_node_index + 1

    updated_tree = tree.replace(
        node_visits=node_visits,
        parent_idx=parent_indices,
        action_from_parent=actions_from_parents,
        children_idx=children_indices,
        children_prior=children_priors,
        children_q_values=children_q_values,
        children_rewards=children_rewards,
        children_visits=children_visits,
        hidden_states=hidden_states,
        next_node_index=next_node_index
    )

    return updated_tree, value

