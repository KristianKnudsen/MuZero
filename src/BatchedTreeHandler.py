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

batch_update = jax.vmap(update)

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

def _ucb_get_child_single(tree, batch_i, node_idx, c1=1.25, c2=19652):
    total_visits = jnp.sum(tree.children_visits[batch_i, node_idx])
    q_values = tree.children_q_values[batch_i, node_idx]
    p_values = tree.children_prior[batch_i, node_idx]
    sa_visits = tree.children_visits[batch_i, node_idx]

    exploration = p_values * (
        jnp.sqrt(total_visits + 1e-8) / (1.0 + sa_visits)
        * (c1 + jnp.log((total_visits + c2 + 1.0)/ c2 + 1e-8))
    )
    return jnp.argmax(q_values + exploration)


def _single_rollout_single(tree, batch_i, max_depth=100, c1=1.25, c2=19652):
    """
    Single-tree version of a single rollout, returning the leaf node index,
    its hidden state, the selected action, and whether a new expansion occurred.
    """
    def cond_fn(carry):
        node_idx, depth, found_new, _ = carry
        return jnp.logical_and(~found_new, depth < max_depth)

    def body_fn(carry):
        node_idx, depth, found_new, _ = carry
        action_chosen = _ucb_get_child_single(tree, batch_i, node_idx, c1, c2)
        child_idx = tree.children_idx[batch_i, node_idx, action_chosen]
        is_unexpanded = (child_idx == UNVISITED)
        found_new = found_new | is_unexpanded

        next_node = jnp.where(is_unexpanded, node_idx, child_idx)
        return (next_node, depth + 1, found_new, action_chosen)

    init = (0, 0, False, UNVISITED)
    leaf_node_idx, _, new_expansion, action_final = jax.lax.while_loop(cond_fn, body_fn, init)
    
    # Retrieve the hidden state at the leaf node.
    # tree.hidden_states has shape (batch_size, max_nodes, hidden_size)
    # We index into batch_i and then leaf_node_idx to get shape (hidden_size,)
    leaf_hidden_state = tree.hidden_states[batch_i, leaf_node_idx]
    
    return leaf_node_idx, leaf_hidden_state, action_final, new_expansion

@jax.jit
def single_rollout(tree, max_depth=100, c1=1.25, c2=19652):
    """
    Batched single rollout for a batch of trees.
    Returns:
      leaf_node_idx: jnp.ndarray of shape (batch_size,)
      leaf_hidden_state: jnp.ndarray of shape (batch_size, hidden_size)
      action_final: jnp.ndarray of shape (batch_size,)
      new_expansion: jnp.ndarray of shape (batch_size,) (typically booleans)
    """
    batch_size = tree.parent_idx.shape[0]
    indices = jnp.arange(batch_size)
    return jax.vmap(lambda i: _single_rollout_single(tree, i, max_depth, c1, c2))(indices)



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

def _add_node_single(tree, batch_i, parent_idx, action_from_parent, reward, child_hidden_state, child_prior):
    """
    Adds a node for a specific batch element `batch_i`.
    """
    new_node_idx = tree.next_node_index[batch_i]

    tree = tree._replace(
        parent_idx=tree.parent_idx.at[batch_i, new_node_idx].set(parent_idx),
        action_from_parent=tree.action_from_parent.at[batch_i, new_node_idx].set(action_from_parent),
        children_idx=tree.children_idx.at[batch_i, parent_idx, action_from_parent].set(new_node_idx),
        children_prior=tree.children_prior.at[batch_i, new_node_idx].set(child_prior),
        children_rewards=tree.children_rewards.at[batch_i, parent_idx, action_from_parent].set(reward),
        hidden_states=tree.hidden_states.at[batch_i, new_node_idx].set(child_hidden_state),
        next_node_index=tree.next_node_index.at[batch_i].add(1),
    )

    return tree, new_node_idx


@jax.jit
def add_node(tree, parents, actions, rewards, child_hidden_states, child_priors):
    batch_size = tree.parent_idx.shape[0]
    batch_indices = jnp.arange(batch_size)

    def add_one(i, p_idx, act, rew, child_hs, child_pr):
        return _add_node_single(tree, i, p_idx, act, rew, child_hs, child_pr)

    return jax.vmap(add_one)(
        batch_indices, parents, actions, rewards, child_hidden_states, child_priors
    )


@jax.jit
def init_root(tree, root_valid_actions, hidden_states, policy_logits):
    """
    Batched initialization of the root node for each tree in 'tree'.
    'tree' has shape (batch_size, max_nodes, ...)
    'root_valid_actions': (batch_size, num_actions)
    'hidden_states': (batch_size, hidden_size)
    'policy_logits': (batch_size, num_actions)
    """

    # Recommended to convert to matchin datatype.
    mask = root_valid_actions.astype(jnp.float32)                          # (batch_size, num_actions)
    masked_logits = jnp.where(mask == 1, policy_logits, -jnp.inf)          # (batch_size, num_actions)
    policy = jax.nn.softmax(masked_logits)                                 # (batch_size, num_actions)

    tree = tree._replace(
        parent_idx=tree.parent_idx.at[:, ROOT_INDEX].set(NO_PARENT),
        # store valid actions for each batch’s root
        root_valid_actions=root_valid_actions,
        # hidden state of root node
        hidden_states=tree.hidden_states.at[:, ROOT_INDEX].set(hidden_states),
        # prior policy for root node
        children_prior=tree.children_prior.at[:, ROOT_INDEX].set(policy),
    )
    return tree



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