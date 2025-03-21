import jax
import jax.numpy as jnp
from typing import NamedTuple

ROOT_INDEX = 0
NO_PARENT = -1
UNVISITED = -1

class TreeData(NamedTuple):
    node_values: jnp.ndarray
    node_visits: jnp.ndarray
    parent_idx: jnp.ndarray
    action_from_parent: jnp.ndarray
    valid_actions_mask: jnp.ndarray
    children_idx: jnp.ndarray
    next_node_index: jnp.ndarray
    max_nodes: int
    num_actions: int

# For vmap batch processing later
def update(x, vals, *indices):
    return x.at[indices].set(vals)

def create_tree(max_nodes=1000, num_actions=9):
    return TreeData(
        node_values = jnp.zeros((max_nodes), dtype=jnp.float32),
        node_visits = jnp.zeros((max_nodes), dtype=jnp.int32),
        parent_idx = jnp.zeros((max_nodes), dtype=jnp.int32),
        action_from_parent = jnp.zeros((max_nodes), dtype=jnp.int32),
        valid_actions_mask=jnp.ones((max_nodes, num_actions), dtype=jnp.int32),
        children_idx = jnp.zeros((max_nodes, num_actions), dtype=jnp.int32),
        next_node_index = jnp.array(1, dtype=jnp.int32),
        max_nodes = max_nodes,
        num_actions = num_actions
    )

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

def has_children(tree, node_idx):
    return jnp.any(tree.children_idx[node_idx] > 0)

def init_root(tree: TreeData, valid_actions=None):
    # Sometimes we dont check for valid actions.
    if valid_actions is None:
        valid_actions = jnp.ones(tree.num_actions, dtype=jnp.int32)

    return tree._replace(
        parent_idx=update(tree.parent_idx, NO_PARENT, ROOT_INDEX),
        valid_actions_mask=update(tree.valid_actions_mask, valid_actions, ROOT_INDEX)
    )

@jax.jit
def get_best_child(tree, node_idx, current_player, c_puct=1.4):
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
    u_sa = c_puct * jnp.sqrt(jnp.log(jnp.maximum(n_parent, 1) + 1e-8) / (n_children + 1e-8))
    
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

def get_best_child_old(tree, node_idx, c_puct=1.4, fn=None):
    """Select best child using UCB (MuZero-compatible)"""
    children = tree.children_idx[node_idx]
    valid_children = (children > 0) & tree.valid_actions_mask[node_idx]
    
    # Future support for custom eval functions
    if fn is not None:
        scores = fn(tree, node_idx, children, valid_children)
    else:
        n_parent = tree.node_visits[node_idx]
        n_children = jnp.where(valid_children, tree.node_visits[children], 1)
        q_children = jnp.where(valid_children, tree.node_values[children], 0.0)  

        explore = c_puct * jnp.sqrt(jnp.log(jnp.maximum(n_parent, 1) + 1e-8) / (n_children + 1e-8))
            
        scores = q_children + explore
    
    scores = jnp.where(valid_children, scores, -jnp.inf)
    best_action = jnp.argmax(scores)
    
    return best_action, children[best_action]

def add_node(tree, parent_idx, action, node_value=0.0, valid_actions=None):
    if valid_actions is None:
        valid_actions = jnp.ones(tree.num_actions, dtype=jnp.int32)

    new_node_idx = tree.next_node_index

    updated_tree: TreeData = tree._replace(
        node_values=update(tree.node_values, node_value, new_node_idx),
        parent_idx=update(tree.parent_idx, parent_idx, new_node_idx),
        action_from_parent=update(tree.action_from_parent, action, new_node_idx),
        children_idx=update(tree.children_idx, new_node_idx, parent_idx, action),
        valid_actions_mask=update(tree.valid_actions_mask, valid_actions, new_node_idx),
        next_node_index=tree.next_node_index + 1
    )
    
    return updated_tree, new_node_idx

