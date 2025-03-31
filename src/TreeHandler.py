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

batch_update = jax.vmap(update)

def create_tree(hidden_size, max_nodes, num_actions):
    return TreeData(
        node_visits=jnp.zeros(max_nodes, dtype=jnp.int32),
        parent_idx=jnp.full(max_nodes, NO_PARENT, dtype=jnp.int32),
        root_valid_actions=jnp.ones(num_actions, dtype=jnp.int32),
        action_from_parent=jnp.full(max_nodes,fill_value=UNVISITED, dtype=jnp.int32),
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

def has_children(tree, node_idx):
    return jnp.any(tree.children_idx[node_idx] != UNVISITED)

@jax.jit
def init_root(tree: TreeData, root_valid_actions, hidden_state, policy_logits):
    # Mask invalid actions
    mask = root_valid_actions.astype(jnp.float32)
    masked_logits = jnp.where(mask == 1.0, policy_logits, -jnp.inf)

    # Softmax over masked logits
    policy = jax.nn.softmax(masked_logits, axis=-1)

    return tree._replace(
        parent_idx=update(tree.parent_idx, NO_PARENT, ROOT_INDEX),
        root_valid_actions=root_valid_actions,
        hidden_states=update(tree.hidden_states, hidden_state, ROOT_INDEX),
        children_prior=update(tree.children_prior, policy, ROOT_INDEX)
    )

@jax.jit
def ucb_get_child(tree: TreeData, node_idx, c1=1.25, c2=19652):
    total_visits = jnp.sum(tree.children_visits[node_idx])

    # Mean action values, policy priors, and action-specific visits
    q_values = tree.children_q_values[node_idx]
    p_values = tree.children_prior[node_idx]
    sa_visits = tree.children_visits[node_idx]

    # Compute the exploration factor
    #   sqrt(total_visits) / (1 + sa_visits) * ( c1 + log((total_visits + c2 + 1) / c2) )
    exploration_term = p_values * (
        jnp.sqrt(total_visits + 1e-8) / (1.0 + sa_visits)
        * (c1 + jnp.log((total_visits + c2 + 1.0) / c2 + 1e-8))
    )

    return jnp.argmax(q_values + exploration_term)

@jax.jit
def backpropagate(tree, node_idx, value, discount, flip=True):
    current_idx = node_idx
    current_value = value

    flip_sign = jnp.where(flip, -1.0, 1.0)

    def cond_fn(state):
        current_idx, *_ = state
        return current_idx != ROOT_INDEX

    def body_fn(state):
        current_idx, current_value, tree, flip_sign = state

        parent_idx = tree.parent_idx[current_idx]
        action = tree.action_from_parent[current_idx]

        reward = tree.children_rewards[parent_idx, action]
        sa_visits = tree.children_visits[parent_idx, action]
        s_visits = tree.node_visits[parent_idx]
        q_old = tree.children_q_values[parent_idx, action]

        sa_visits += 1
        s_visits += 1

        current_value = reward + discount * (flip_sign * current_value)
        flip_sign = jnp.where(flip, -flip_sign, flip_sign)  # alternate if flip=True

        q_new = q_old + (current_value - q_old) / sa_visits

        tree = tree._replace(
            children_q_values=update(tree.children_q_values, q_new, parent_idx, action),
            children_visits=update(tree.children_visits, sa_visits, parent_idx, action),
            node_visits=update(tree.node_visits, s_visits, parent_idx)
        )

        return parent_idx, current_value, tree, flip_sign

    # Use lax.while_loop to keep it jit-compatible
    current_idx, current_value, tree, _ = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (current_idx, current_value, tree, flip_sign)
    )

    return tree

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

@jax.jit
def single_rollout(tree: TreeData, max_depth=100, c1=1.25, c2=19652):
    """
    Performs a single MCTS rollout by repeatedly calling ucb_get_child(...)
    and descending the tree until:
      (1) An unexpanded edge is found, or
      (2) The search depth exceeds max_depth.
    
    Returns a tuple:
      (leaf_node_idx, action, new_expansion)
    where:
      - `leaf_node_idx` is the index of the current node (at which an unexpanded edge was found
         or the depth limit was reached).
      - `action` is the action chosen at that node (if an unexpanded edge is found, this is the
         action that leads to the unexpanded node; if the depth limit is reached, this is the last
         selected action).
      - `new_expansion` is a boolean flag indicating whether the returned leaf has an unexpanded edge
         (True) or if it was reached solely due to the depth limit (False).
    """
    def cond_fn(carry):
        node_idx, depth, new_expansion, action = carry
        # Continue if we haven't found an unexpanded edge and haven't hit max_depth.
        return jnp.logical_and(~new_expansion, depth < max_depth)

    def body_fn(carry):
        node_idx, depth, new_expansion, action = carry
        # Use the existing UCB selection to choose an action at this node.
        action_chosen = ucb_get_child(tree, node_idx, c1, c2)
        child_idx = tree.children_idx[node_idx, action_chosen]
        is_unexpanded = (child_idx == UNVISITED)
        # If we find an unexpanded edge, mark it.
        new_expansion = new_expansion | is_unexpanded
        # If unexpanded, we stay at the current node; else, we descend.
        node_idx = jnp.where(is_unexpanded, node_idx, child_idx)
        # Pass along the chosen action (which is valid either way)
        action = action_chosen
        depth = depth + 1
        return node_idx, depth, new_expansion, action

    # Initialize: start at root node 0, depth 0, not found new expansion, dummy action.
    init = (jnp.int32(0), jnp.int32(0), False, jnp.int32(UNVISITED))
    leaf_node_idx, depth_final, new_expansion, action_final = jax.lax.while_loop(
        cond_fn, body_fn, init
    )

    return leaf_node_idx, action_final, new_expansion
