import jax
import jax.numpy as jnp
from typing import NamedTuple

ROOT_INDEX = 0
NO_PARENT = -1
UNVISITED = -1

#--------------------------------------------------------------------
# A small helper to do partial indexing updates (like .at[...] = ...)
# plus a batched version if needed.
#--------------------------------------------------------------------
def update(key, vals, *indices):
    """
    Single update: key.at[indices].set(vals)
    Example usage: 
        new_arr = update(arr, value, i, j)
    """
    return key.at[indices].set(vals)

#--------------------------------------------------------------------
# TreeData with a batch dimension
#   shapes: (batch_size, max_nodes, ...)
#--------------------------------------------------------------------
class TreeData(NamedTuple):
    node_visits: jnp.ndarray          # (batch_size, max_nodes)
    parent_idx: jnp.ndarray           # (batch_size, max_nodes)
    root_valid_actions: jnp.ndarray   # (batch_size, num_actions)
    action_from_parent: jnp.ndarray   # (batch_size, max_nodes)
    children_idx: jnp.ndarray         # (batch_size, max_nodes, num_actions)
    children_prior: jnp.ndarray       # (batch_size, max_nodes, num_actions)
    children_q_values: jnp.ndarray    # (batch_size, max_nodes, num_actions)
    children_rewards: jnp.ndarray     # (batch_size, max_nodes, num_actions)
    children_visits: jnp.ndarray      # (batch_size, max_nodes, num_actions)
    hidden_states: jnp.ndarray        # (batch_size, max_nodes, hidden_size)
    next_node_index: jnp.ndarray      # (batch_size,)
    max_nodes: int
    num_actions: int

def create_tree(batch_size, hidden_size, max_nodes, num_actions) -> TreeData:
    """
    Initializes a batch of trees, each with max_nodes capacity.
    """
    return TreeData(
        node_visits=jnp.zeros((batch_size, max_nodes), dtype=jnp.int32),
        parent_idx=jnp.full((batch_size, max_nodes), NO_PARENT, dtype=jnp.int32),
        root_valid_actions=jnp.ones((batch_size, num_actions), dtype=jnp.int32),
        action_from_parent=jnp.full((batch_size, max_nodes), UNVISITED, dtype=jnp.int32),
        children_idx=jnp.full((batch_size, max_nodes, num_actions), UNVISITED, dtype=jnp.int32),
        children_prior=jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.float32),
        children_q_values=jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.float32),
        children_rewards=jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.float32),
        children_visits=jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.int32),
        hidden_states=jnp.zeros((batch_size, max_nodes, hidden_size), dtype=jnp.float32),
        next_node_index=jnp.ones((batch_size,), dtype=jnp.int32),
        max_nodes=max_nodes,
        num_actions=num_actions
    )

#--------------------------------------------------------------------------
# "Single" versions (assume each input is just one tree), no batch dimension
#--------------------------------------------------------------------------

def _init_root_single(tree_single, valid_actions_single, hidden_state_single, policy_logits_single):
    """
    Single-tree version of 'init_root': 
    sets root node fields (parent = NO_PARENT, prior = softmax(...), etc.).
    """
    # mask invalid actions
    mask = valid_actions_single.astype(jnp.float32)
    masked_logits = jnp.where(mask == 1, policy_logits_single, -jnp.inf)
    policy = jax.nn.softmax(masked_logits)

    # All updates are for node_idx=0
    tree_single = tree_single._replace(
        parent_idx=update(tree_single.parent_idx, NO_PARENT, ROOT_INDEX),
        root_valid_actions=valid_actions_single,
        hidden_states=update(tree_single.hidden_states, hidden_state_single, ROOT_INDEX),
        children_prior=update(tree_single.children_prior, policy, ROOT_INDEX)
    )
    return tree_single

def _ucb_get_child_single(tree_single, node_idx, c1=1.25, c2=19652):
    """
    Single-tree version of 'ucb_get_child'.
    """
    total_visits = jnp.sum(tree_single.children_visits[node_idx])
    q_values = tree_single.children_q_values[node_idx]
    p_values = tree_single.children_prior[node_idx]
    sa_visits = tree_single.children_visits[node_idx]

    exploration = p_values * (
        jnp.sqrt(total_visits + 1e-8) / (1.0 + sa_visits)
        * (c1 + jnp.log((total_visits + c2 + 1.0)/ c2 + 1e-8))
    )
    return jnp.argmax(q_values + exploration)

def _single_rollout_single(tree_single, max_depth=100, c1=1.25, c2=19652):
    """
    Single-tree version of a single rollout:
      repeatedly select actions via UCB, descend,
      stop if we find an unexpanded child or exceed max_depth.
    Returns: (leaf_node_idx, action, new_expansion_bool)
    """

    def cond_fn(carry):
        node_idx, depth, found_new, _ = carry
        keep_going = jnp.logical_and(~found_new, depth < max_depth)
        return keep_going

    def body_fn(carry):
        node_idx, depth, found_new, _ = carry
        action_chosen = _ucb_get_child_single(tree_single, node_idx, c1, c2)
        child_idx = tree_single.children_idx[node_idx, action_chosen]
        is_unexpanded = (child_idx == UNVISITED)
        found_new = found_new | is_unexpanded

        next_node = jnp.where(is_unexpanded, node_idx, child_idx)
        return (next_node, depth+1, found_new, action_chosen)

    init = (0, 0, False, UNVISITED)
    leaf_node_idx, _, new_expansion, action_final = jax.lax.while_loop(cond_fn, body_fn, init)
    return leaf_node_idx, action_final, new_expansion

def _backprop_single(tree_single, node_idx, value, discount, flip=True):
    """
    Single-tree version of 'backpropagate'.
    """
    flip_sign = jnp.where(flip, -1.0, 1.0)
    cur_idx = node_idx
    cur_val = value

    def cond_fn(state):
        idx, *_ = state
        return (idx != ROOT_INDEX)

    def body_fn(state):
        idx, val, t, sign = state
        par = t.parent_idx[idx]
        act = t.action_from_parent[idx]

        old_sa_visits = t.children_visits[par, act]
        old_s_visits  = t.node_visits[par]
        old_q         = t.children_q_values[par, act]
        rew           = t.children_rewards[par, act]

        new_sa_visits = old_sa_visits + 1
        new_s_visits  = old_s_visits  + 1

        val = rew + discount*(sign*val)   # flip sign each level if flip=True
        new_q = old_q + (val - old_q)/(new_sa_visits)

        t = t._replace(
            children_visits=update(t.children_visits, new_sa_visits, par, act),
            node_visits=update(t.node_visits, new_s_visits, par),
            children_q_values=update(t.children_q_values, new_q, par, act),
        )
        # flip sign for next level up if flip=True
        sign = jnp.where(flip, -sign, sign)
        return (par, val, t, sign)

    _, cur_val, new_tree, _ = jax.lax.while_loop(cond_fn, body_fn, (cur_idx, cur_val, tree_single, flip_sign))
    return new_tree

def _add_node_single(tree_single, parent_idx, action_from_parent, reward, child_hidden_state, child_prior):
    """
    Single-tree version of node expansion:
      uses tree_single.next_node_index to assign new node ID.
    """
    new_node_idx = tree_single.next_node_index
    t = tree_single._replace(
        parent_idx=update(tree_single.parent_idx, parent_idx, new_node_idx),
        action_from_parent=update(tree_single.action_from_parent, action_from_parent, new_node_idx),
        children_idx=update(tree_single.children_idx, new_node_idx, parent_idx, action_from_parent),
        children_prior=update(tree_single.children_prior, child_prior, new_node_idx),
        children_rewards=update(tree_single.children_rewards, reward, parent_idx, action_from_parent),
        hidden_states=update(tree_single.hidden_states, child_hidden_state, new_node_idx),
        next_node_index=tree_single.next_node_index + 1
    )
    return t, new_node_idx

#--------------------------------------------------------------------------
# Batched versions: we vmap the single-tree versions.
#--------------------------------------------------------------------------

@jax.jit
def init_root(tree, root_valid_actions, hidden_states, policy_logits):
    """
    Batched initialization of the root nodes for a batch of trees.

    Args:
      tree: TreeData containing a batch of trees.
            - tree.node_visits, tree.parent_idx, etc. have shape (batch_size, max_nodes, ...)
      root_valid_actions: jnp.ndarray of shape (batch_size, num_actions)
            - Each row indicates which actions are valid for the corresponding tree's root.
      hidden_states: jnp.ndarray of shape (batch_size, hidden_size)
            - The initial hidden state for each tree's root node.
      policy_logits: jnp.ndarray of shape (batch_size, num_actions)
            - The raw logits from which the action priors are computed.

    Returns:
      A new TreeData instance where, for each tree in the batch:
         - The root node (index 0) has its parent set to NO_PARENT.
         - The hidden state of the root node is updated.
         - The prior probabilities at the root are computed via softmax over masked logits.
         - The valid actions at the root are set.
      The output TreeData has the same batch dimensions as the input.
    """
    return jax.vmap(_init_root_single)(
        tree, root_valid_actions, hidden_states, policy_logits
    )

@jax.jit
def single_rollout(tree, max_depth=100, c1=1.25, c2=19652):
    """
    Batched single rollout for a batch of trees.

    Args:
      tree: TreeData with a batch dimension, i.e. all arrays in tree have shape (batch_size, ...)
      max_depth: int scalar, the maximum search depth allowed per rollout.
      c1, c2: float scalars, constants used in the UCB exploration term.

    Returns:
      A tuple of three jnp.ndarrays, each with shape (batch_size,):
         - leaf_node_indices: the final node index reached for each tree.
         - final_actions: the action chosen at the leaf for each tree.
         - new_expansion_flags: boolean flags indicating whether a new (unexpanded) edge was found.
    """
    return jax.vmap(_single_rollout_single, in_axes=(0, None, None, None))(
        tree, max_depth, c1, c2
    )

@jax.jit
def backpropagate(tree, node_indices, values, discount, flip=True):
    """
    Batched backpropagation (update) for a batch of trees.

    Args:
      tree: TreeData with batch dimension; each field shape is (batch_size, ...).
      node_indices: jnp.ndarray of shape (batch_size,)
            - The node indices from which to start backpropagation for each tree.
      values: jnp.ndarray of shape (batch_size,)
            - The value to backpropagate from each node.
      discount: float scalar, the discount factor for reward propagation.
      flip: bool scalar, if True alternates the sign of values at each level (useful for two-player games).

    Returns:
      A new TreeData instance with updated fields, still maintaining the batch shape.
      The updates (e.g., increased visit counts and updated Q-values) have been applied for each tree in the batch.
    """
    return jax.vmap(_backprop_single, in_axes=(0, 0, 0, None, None))(
        tree, node_indices, values, discount, flip
    )


@jax.jit
def add_node(tree, parents, actions, rewards, child_hidden_states, child_priors):
    """
    Batched add_node: each entry is a separate addition in the batch.
      parents, actions, rewards => shape [batch_size]
      child_hidden_states => shape [batch_size, hidden_size]
      child_priors => shape [batch_size, num_actions]
    Returns (updated_tree, new_node_indices) with new_node_indices shape [batch_size].
    """
    def add_one(tree_single, p_idx, act, rew, child_hs, child_pr):
        return _add_node_single(tree_single, p_idx, act, rew, child_hs, child_pr)

    new_trees, new_ids = jax.vmap(add_one)(
        tree, parents, actions, rewards, child_hidden_states, child_priors
    )
    return new_trees, new_ids
