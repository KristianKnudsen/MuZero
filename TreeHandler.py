import jax
import jax.numpy as jnp
from typing import NamedTuple

ROOT_INDEX = 0
NO_PARENT = -1
UNVISITED = -1

class TreeData(NamedTuple):
    node_visits: jnp.ndarray                # [max_nodes] - Visit count per node
    parent_idx: jnp.ndarray                 # [max_nodes] - Index of parent node
    root_valid_actions: jnp.ndarray         # [num_actions] - Valid actions at root
    action_from_parent: jnp.ndarray         # [max_nodes] - Action that led to this node from parent
    children_idx: jnp.ndarray               # [max_nodes, num_actions] - Child node index for each action
    children_prior: jnp.ndarray             # [max_nodes, num_actions] - Prior P(s, a) from prediction network
    children_q_values: jnp.ndarray          # [max_nodes, num_actions] - Average value per (node, action)
    children_rewards: jnp.ndarray           # [max_nodes, num_actions] - Average reward per (node, action)
    children_visits: jnp.ndarray            # [max_nodes, num_actions] - Visit count per (node, action)
    hidden_states: jnp.ndarray              # [max_nodes, hidden_size] - Hidden state per node
    next_node_index: jnp.ndarray            # Next available node index
    max_nodes: int                          # Max number of nodes in the tree
    num_actions: int                        # Number of discrete actions

# For vmap batch processing later
def update(key, vals, *indices):
    return key.at[indices].set(vals)

# Patched
def create_tree(hidden_size, max_nodes, num_actions):
    return TreeData(
        node_visits=jnp.zeros(max_nodes, dtype=jnp.int32),
        parent_idx=jnp.full(max_nodes, NO_PARENT, dtype=jnp.int32),
        root_valid_actions=jnp.ones(num_actions, dtype=jnp.int32),
        action_from_parent=jnp.zeros(max_nodes, dtype=jnp.int32),
        children_idx=jnp.full((max_nodes, num_actions), fill_value=UNVISITED, dtype=jnp.int32),
        children_prior=jnp.zeros((max_nodes, num_actions), dtype=jnp.float32),
        children_q_values=jnp.zeros((max_nodes, num_actions), dtype=jnp.float32),
        children_rewards=jnp.zeros((max_nodes, num_actions), dtype=jnp.float32),
        children_visits=jnp.zeros((max_nodes, num_actions), dtype=jnp.int32),
        hidden_states=jnp.zeros((max_nodes, hidden_size), dtype=jnp.float32),
        next_node_index = jnp.array(1, dtype=jnp.int32),
        max_nodes=max_nodes,
        num_actions=num_actions
    )

# Outdated
def update_node_value(tree, node_idx, reward):

    old_visits = tree.node_visits[node_idx]
    new_visits = old_visits + 1
    old_value = tree.node_values[node_idx]
    
    # Incremental average: Q_new = Q_old + (reward - Q_old) / N_new
    value_update = (reward - old_value) / new_visits
    new_value = old_value + value_update
    
    return tree._replace(
        node_values=update(tree.node_values, new_value, node_idx),
        node_visits=update(tree.node_visits, new_visits, node_idx)
    )

def backpropagate(tree, node_idx, value, discount):
    current_idx = node_idx
    current_value = value

    while current_idx != ROOT_INDEX:
        parent_idx = tree.parent_idx[current_idx]
        action = tree.action_from_parent[current_idx]
        reward = tree.children_rewards[parent_idx, action]
        sa_visits = tree.children_visits[parent_idx, action]
        s_visits = tree.node_visits[parent_idx]
        q_old = tree.children_q_values[parent_idx, action]

        sa_visits = sa_visits + 1
        s_visits = s_visits + 1

        current_value = reward + discount * current_value
        q_new = q_old + (current_value - q_old) / (sa_visits + 1)

        tree = tree._replace(
            children_q_values=update(tree.children_q_values, q_new, parent_idx, action),
            children_visits=update(tree.children_visits, sa_visits, parent_idx, action),
            node_visits=update(tree.node_visits, s_visits, parent_idx)
        )

        current_idx = parent_idx

    return tree

# Patched
def has_children(tree, node_idx):
    return jnp.any(tree.children_idx[node_idx] != UNVISITED)

# Patched
@jax.jit
def init_root(tree: TreeData, root_valid_actions):
    return tree._replace(
        parent_idx=update(tree.parent_idx, NO_PARENT, ROOT_INDEX),
        valid_actions_mask=update(tree.root_valid_actions, root_valid_actions, ROOT_INDEX)
    )


def ucb_get_child(tree, node_idx, to_max=True, c_puct=1.4):
    


# Outdated
@jax.jit
def get_best_child_old(tree, node_idx, current_player, c_puct=1.4):
    """
    Select best child using UCB with correct player perspective in a JIT-compatible way
    
    Args:
        tree: The MCTS tree
        node_idx: Current node index
        current_player: Current player (1 or -1)
        c_puct: Exploration constant
    
    Returns:
        best_action, best_child_idx
    """
    children = tree.children_idx[node_idx]
    valid_children = (children > 0) & tree.valid_actions_mask[node_idx]
    
    # Get data for valid children only
    masked_children = jnp.where(valid_children, children, 0)
    n_parent = tree.node_visits[node_idx]
    n_children = jnp.where(valid_children, tree.node_visits[masked_children], jnp.ones_like(children))
    q_children = jnp.where(valid_children, tree.node_values[masked_children], jnp.zeros_like(children, dtype=jnp.float32))
    
    # Calculate exploration bonus term u(s,a)
    # parent visit has not yet updated.
    u_sa = c_puct * jnp.sqrt(jnp.log(n_parent) / (n_children + 1))
    
    # Apply the correct formula based on current player without using if/else
    # Player 1 (current_player=1): q_children + u_sa
    # Player 2 (current_player=-1): -q_children + u_sa
    # We can use: current_player * q_children + u_sa
    scores = current_player * q_children + u_sa
    
    # Mask invalid moves
    scores = jnp.where(valid_children, scores, -jnp.inf)
    
    # Get best action and child
    best_action = jnp.argmax(scores)
    best_child = children[best_action]
    
    return best_action, best_child

# Patched
@jax.jit
def add_node(tree, 
            parent_idx, 
            action_from_parent,
            action_reward, 
            child_hidden_state,
            child_prior):

    new_node_idx = tree.next_node_index

    updated_tree = tree._replace(
        parent_idx=update(tree.parent_idx, parent_idx, new_node_idx),
        action_from_parent=update(tree.action_from_parent, action_from_parent, new_node_idx),
        children_idx=update(tree.children_idx, new_node_idx, parent_idx, action_from_parent),
        children_prior=update(tree.children_prior, child_prior, new_node_idx),
        children_rewards=update(tree.children_rewards, action_reward, parent_idx, action_from_parent),
        hidden_states=update(tree.hidden_states, child_hidden_state, new_node_idx),
        next_node_index=tree.next_node_index + 1
    )
    
    return updated_tree, new_node_idx

