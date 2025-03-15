import jax
import jax.numpy as jnp
from typing import NamedTuple

ROOT_INDEX = 0
NO_PARENT = -1
UNVISITED = -1

class TreeData(NamedTuple):
    node_values: jnp.ndarray
    node_visits: jnp.ndarray
    parents: jnp.ndarray
    action_from_parent: jnp.ndarray
    children_index: jnp.ndarray
    next_node_index: jnp.ndarray
    batch_size: int
    max_nodes: int
    num_actions: int

def create_tree(batch_size=1, max_nodes=1000, num_actions=9):
    return TreeData(
        node_values=jnp.zeros((batch_size, max_nodes), dtype=jnp.float32),
        node_visits=jnp.zeros((batch_size, max_nodes), dtype=jnp.int32),
        parents=jnp.full((batch_size, max_nodes), NO_PARENT, dtype=jnp.int32),
        action_from_parent=jnp.zeros((batch_size, max_nodes), dtype=jnp.int32),
        children_index=jnp.full((batch_size, max_nodes, num_actions), UNVISITED, dtype=jnp.int32),
        next_node_index=jnp.ones((batch_size,), dtype=jnp.int32),
        batch_size=batch_size,
        max_nodes=max_nodes,
        num_actions=num_actions,
    )

def initialize_root(tree, batch_idx):
    node_visits = update(tree.node_visits, 0, batch_idx, ROOT_INDEX)
    node_values = update(tree.node_values, 0.0, batch_idx, ROOT_INDEX)
    parents = update(tree.parents, NO_PARENT, batch_idx, ROOT_INDEX)
    
    return tree._replace(
        node_visits=node_visits,
        node_values=node_values,
        parents=parents
    )

def add_node(tree, batch_idx, parent_idx, action, node_value=0.0):
    new_node_idx = tree.next_node_index[batch_idx]
    
    node_visits = update(tree.node_visits, 0, batch_idx, new_node_idx)
    node_values = update(tree.node_values, node_value, batch_idx, new_node_idx)
    parents = update(tree.parents, parent_idx, batch_idx, new_node_idx)
    action_from_parent = update(tree.action_from_parent, action, batch_idx, new_node_idx)
    children_index = update(tree.children_index, new_node_idx, batch_idx, parent_idx, action)
    next_node_index = update(tree.next_node_index, new_node_idx + 1, batch_idx)
    
    return tree._replace(
        node_visits=node_visits,
        node_values=node_values,
        parents=parents,
        action_from_parent=action_from_parent,
        children_index=children_index,
        next_node_index=next_node_index
    ), new_node_idx

def expand_all_children(tree, batch_idx, parent_idx, valid_actions=None, node_values=None):
    # If valid_actions not provided, expand all possible actions
    if valid_actions is None:
        valid_actions = jnp.arange(tree.num_actions)
    
    num_actions = valid_actions.shape[0]
    start_idx = tree.next_node_index[batch_idx]
    new_indices = jnp.arange(start_idx, start_idx + num_actions)
    
    if node_values is None:
        node_values = jnp.zeros((num_actions,), dtype=jnp.float32)
    
    # Create a function to update all nodes in a loop
    def expand_loop(tree_state, i):
        tree, action_idx = tree_state
        action = valid_actions[action_idx]
        new_idx = new_indices[action_idx]
        value = node_values[action_idx] if node_values is not None else 0.0
        
        # Update tree for this child
        updated_tree = tree._replace(
            node_visits=update(tree.node_visits, 0, batch_idx, new_idx),
            node_values=update(tree.node_values, value, batch_idx, new_idx),
            parents=update(tree.parents, parent_idx, batch_idx, new_idx),
            action_from_parent=update(tree.action_from_parent, action, batch_idx, new_idx),
            children_index=update(tree.children_index, new_idx, batch_idx, parent_idx, action)
        )
        
        return (updated_tree, action_idx + 1), None
    
    # Run the loop to expand all children
    init_state = (tree, 0)
    (updated_tree, _), _ = jax.lax.scan(
        lambda state, i: expand_loop(state, i),
        init_state,
        jnp.arange(num_actions)
    )
    
    # Update next_node_index after adding all children
    final_tree = updated_tree._replace(
        next_node_index=update(updated_tree.next_node_index, start_idx + num_actions, batch_idx)
    )
    
    return final_tree, new_indices

def update_node(tree, batch_idx, node_idx, value):
    visits = tree.node_visits[batch_idx, node_idx]
    new_visits = visits + 1
    new_value = (tree.node_values[batch_idx, node_idx] * visits + value) / new_visits
    
    node_visits = update(tree.node_visits, new_visits, batch_idx, node_idx)
    node_values = update(tree.node_values, new_value, batch_idx, node_idx)
    
    return tree._replace(
        node_visits=node_visits,
        node_values=node_values
    )

def update_path(tree, batch_idx, start_node_idx, value):
    def update_ancestor(state, _):
        current_tree, node_idx = state
        
        # Update current node
        visits = current_tree.node_visits[batch_idx, node_idx]
        new_visits = visits + 1
        new_value = (current_tree.node_values[batch_idx, node_idx] * visits + value) / new_visits
        
        current_tree = current_tree._replace(
            node_visits=update(current_tree.node_visits, new_visits, batch_idx, node_idx),
            node_values=update(current_tree.node_values, new_value, batch_idx, node_idx)
        )
        
        # Get parent for next iteration
        parent_idx = current_tree.parents[batch_idx, node_idx]
        
        # Continue only if not at root
        continue_flag = parent_idx != NO_PARENT
        
        return (current_tree, parent_idx), continue_flag
    
    # Use while loop for early termination
    init_state = (tree, start_node_idx)
    
    def cond_fun(state):
        _, node_idx = state
        return node_idx != NO_PARENT
    
    def body_fun(state):
        tree_state, _ = update_ancestor(state, None)
        return tree_state
    
    final_state = jax.lax.while_loop(cond_fun, body_fun, init_state)
    return final_state[0]

def get_children(tree, batch_idx, node_idx):
    children = tree.children_index[batch_idx, node_idx]
    valid_mask = children != UNVISITED
    return children, valid_mask

def select_child_ucb(tree, batch_idx, node_idx, c=1.41):
    parent_visits = tree.node_visits[batch_idx, node_idx]
    children = tree.children_index[batch_idx, node_idx]
    
    # Create mask for valid children
    valid_mask = children != UNVISITED
    
    # Get values and visit counts for all children
    child_values = jnp.zeros(tree.num_actions, dtype=jnp.float32)
    child_visits = jnp.zeros(tree.num_actions, dtype=jnp.int32)
    
    for action in range(tree.num_actions):
        child_idx = tree.children_index[batch_idx, node_idx, action]
        is_valid = child_idx != UNVISITED
        
        # Only update for valid children
        child_values = jnp.where(
            is_valid,
            update(child_values, tree.node_values[batch_idx, child_idx], action),
            child_values
        )
        
        child_visits = jnp.where(
            is_valid,
            update(child_visits, tree.node_visits[batch_idx, child_idx], action),
            child_visits
        )
    
    # Calculate UCB scores
    exploit = child_values
    # Small epsilon to avoid division by zero
    explore = c * jnp.sqrt(jnp.log(parent_visits + 1) / (child_visits + 1e-8))
    ucb_scores = jnp.where(valid_mask, exploit + explore, -jnp.inf)
    
    # Select best action based on UCB
    best_action = jnp.argmax(ucb_scores)
    best_child_idx = children[best_action]
    
    return best_action, best_child_idx