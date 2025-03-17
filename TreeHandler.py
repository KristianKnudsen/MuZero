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
        valid_actions_mask=jnp.ones((max_nodes, num_actions), dtype=jnp.bool_),
        children_idx = jnp.zeros((max_nodes), dtype=jnp.int32),
        next_node_index = jnp.array(1, dtype=jnp.int32),
        max_nodes = max_nodes,
        num_actions = num_actions
    )

def init_root(tree: TreeData, valid_actions=None):

    # Sometimes we dont check for valid actions.
    if valid_actions is None:
        valid_actions = jnp.ones(tree.num_actions, dtype=jnp.bool_)

    return tree.replace(
        parents=update(tree.parents, NO_PARENT, ROOT_INDEX),
        valid_actions_mask=update(tree.valid_actions_mask, valid_actions, ROOT_INDEX)
    )

def add_node(tree, parent_idx, action, node_value=0.0, valid_actions=None):
    if valid_actions is None:
        valid_actions = jnp.ones(tree.num_actions, dtype=jnp.bool_)

    new_node_idx = tree.next_node_index

    updated_tree: TreeData = tree.replace(
        node_values=update(tree.node_values, node_value, new_node_idx),
        parents=update(tree.parents, parent_idx, new_node_idx),
        action_from_parent=update(tree.action_from_parent, action, new_node_idx),
        children_idx=update(tree.children_idx, new_node_idx, parent_idx, action),
        valid_actions_mask=update(tree.valid_actions_mask, valid_actions, new_node_idx),
        next_node_index=tree.next_node_index + 1
    )
    
    return updated_tree, new_node_idx

