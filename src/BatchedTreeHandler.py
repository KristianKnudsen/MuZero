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
# Outdated ^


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
        next_node_index=jnp.ones((batch_size,), dtype=jnp.int32)
    )

def reset_tree(tree: TreeData) -> TreeData:
    return tree._replace(
        node_visits=jnp.zeros_like(tree.node_visits),
        parent_idx=jnp.full_like(tree.parent_idx, NO_PARENT),
        root_valid_actions=jnp.ones_like(tree.root_valid_actions),
        action_from_parent=jnp.full_like(tree.action_from_parent, UNVISITED),
        children_idx=jnp.full_like(tree.children_idx, UNVISITED),
        children_prior=jnp.zeros_like(tree.children_prior),
        children_q_values=jnp.zeros_like(tree.children_q_values),
        children_rewards=jnp.zeros_like(tree.children_rewards),
        children_visits=jnp.zeros_like(tree.children_visits),
        hidden_states=jnp.zeros_like(tree.hidden_states),
        next_node_index=jnp.ones_like(tree.next_node_index),
    )

def init_root(tree, root_valid_actions, hidden_states, policy_logits, rng, d_noise, epsilon, alpha):
    mask = root_valid_actions.astype(jnp.float32)
    masked_logits = jnp.where(mask == 1, policy_logits, -jnp.inf)
    policy = jax.nn.softmax(masked_logits)

    def add_noise(policy):
        noise = jax.random.dirichlet(rng, alpha * jnp.ones(policy.shape[-1]), shape=(policy.shape[0],))
        noise = noise * mask
        noise = noise / (noise.sum(axis=1, keepdims=True) + 1e-8)
        noisy = (1 - epsilon) * policy + epsilon * noise
        noisy = noisy * mask
        return noisy / (noisy.sum(axis=1, keepdims=True) + 1e-8)

    policy = jax.lax.cond(d_noise, add_noise, lambda p: p, policy)

    tree = tree._replace(
        parent_idx=tree.parent_idx.at[:, ROOT_INDEX].set(NO_PARENT),
        root_valid_actions=root_valid_actions,
        hidden_states=tree.hidden_states.at[:, ROOT_INDEX].set(hidden_states),
        children_prior=tree.children_prior.at[:, ROOT_INDEX].set(policy),
    )
    return tree


# ---------------------------------------------------------------------
# Single-tree versions (assume each field has shape (max_nodes, ...) with no batch dimension)
# ---------------------------------------------------------------------

def _ucb_get_child_single(tree_single, node_idx, c1=1.25, c2=19652):
    """
    UCB action selection for a *single tree* (no batch dimension).
    Args:
      tree_single.children_visits: shape (max_nodes, num_actions)
      ...
    Returns:
      action: int scalar
    """
    # shape: (num_actions,)
    sa_visits = tree_single.children_visits[node_idx]
    q_values  = tree_single.children_q_values[node_idx]
    p_values  = tree_single.children_prior[node_idx]

    total_visits = jnp.sum(sa_visits)
    exploration = p_values * (
        jnp.sqrt(total_visits + 1e-8) / (1.0 + sa_visits)
        * (c1 + jnp.log((total_visits + c2 + 1.0) / c2 + 1e-8))
    )

    scores = q_values + exploration

    # Mask out root's illegal moves: those with zero prior at root
    scores = jax.lax.cond(
        node_idx == ROOT_INDEX,
        lambda s: jnp.where(tree_single.children_prior[ROOT_INDEX] == 0.0, -jnp.inf, s),
        lambda s: s,
        scores
    )
    return jnp.argmax(scores)

def _single_rollout_single(tree_single, max_depth=100, c1=1.25, c2=19652):
    """
    Single-tree rollout: repeatedly calls _ucb_get_child_single until it hits
    an unexpanded node or exceeds max_depth.
    
    Args:
      tree_single: a single tree's data. shapes:
        - children_visits, children_q_values, children_idx -> (max_nodes, num_actions)
        - hidden_states -> (max_nodes, hidden_size)
      max_depth, c1, c2: scalars for MCTS
    Returns:
      (leaf_node_idx, leaf_hidden_state, action_final, new_expansion_bool)
    """
    def cond_fn(carry):
        node_idx, depth, found_new, _ = carry
        return jnp.logical_and(~found_new, depth < max_depth)

    def body_fn(carry):
        node_idx, depth, found_new, _ = carry
        action_chosen = _ucb_get_child_single(tree_single, node_idx, c1, c2)
        child_idx = tree_single.children_idx[node_idx, action_chosen]
        is_unexpanded = (child_idx == UNVISITED)

        found_new = found_new | is_unexpanded
        next_node = jnp.where(is_unexpanded, node_idx, child_idx)

        return (next_node, depth + 1, found_new, action_chosen)

    init = (ROOT_INDEX, 0, False, jnp.int32(UNVISITED))
    leaf_node_idx, _, new_expansion, action_final = jax.lax.while_loop(cond_fn, body_fn, init)
    
    leaf_hidden_state = tree_single.hidden_states[leaf_node_idx]  # shape (hidden_size,)

    return leaf_node_idx, leaf_hidden_state, action_final, new_expansion

# ---------------------------------------------------------------------
# Batched version: we vmap _single_rollout_single over axis=0 of `tree`
# ---------------------------------------------------------------------
def single_rollout(tree, max_depth, c1, c2):
    """
    Batched single rollout for a batch of trees.

    Args:
      tree: TreeData with each field shape (batch_size, max_nodes, ...)
      max_depth, c1, c2: scalars

    Returns:
      leaf_node_indices: shape (batch_size,)
      leaf_hidden_states: shape (batch_size, hidden_size)
      final_actions: shape (batch_size,)
      new_expansions: shape (batch_size,) (bool)
    """
    # We rely on JAX to split the NamedTuple across its first dimension (the batch).
    # That means for each of the N items in the batch, JAX calls _single_rollout_single
    # with shapes (max_nodes, ...) for node_visits, children_idx, etc.
    return jax.vmap(
        _single_rollout_single,     # the single-tree function
        in_axes=(0, None, None, None)  
    )(tree, max_depth, c1, c2)

def _backprop_single(tree_single, node_idx, value, discount, flip):
    """
    Single-tree version of 'backpropagate'.
    `tree_single` has shape (max_nodes, ...) with no batch dimension.
    node_idx, value are scalars for the node from which we backprop.
    discount is a scalar, flip is a boolean.
    """
    flip_sign = jnp.where(flip, -1.0, 1.0)
    cur_idx = node_idx
    cur_val = value

    def cond_fn(state):
        idx, *_ = state
        return (idx != ROOT_INDEX)

    def body_fn(state):
        idx, val, t, sign = state

        # gather parent & action
        par = t.parent_idx[idx]       # shape: ()
        act = t.action_from_parent[idx]  # shape: ()

        old_sa_visits = t.children_visits[par, act]  # shape: ()
        old_s_visits  = t.node_visits[par]           # shape: ()
        old_q         = t.children_q_values[par, act]  # ()
        rew           = t.children_rewards[par, act]    # ()

        # increment visits
        new_sa_visits = old_sa_visits + 1
        new_s_visits  = old_s_visits  + 1

        # compute new Q
        val = rew + discount * (sign * val)    # shape: ()
        new_q = old_q + (val - old_q) / new_sa_visits

        # do partial updates with .at[...].set(...)
        updated_children_visits = t.children_visits.at[par, act].set(new_sa_visits)
        updated_node_visits     = t.node_visits.at[par].set(new_s_visits)
        updated_children_q_vals = t.children_q_values.at[par, act].set(new_q)

        # rebuild the tree with updated arrays
        t = t._replace(
            children_visits=updated_children_visits,
            node_visits=updated_node_visits,
            children_q_values=updated_children_q_vals
        )

        # flip sign if flip=True
        sign = jnp.where(flip, -sign, sign)

        return (par, val, t, sign)

    # run the while loop until we reach the root
    _, cur_val, new_tree, _ = jax.lax.while_loop(cond_fn, body_fn, (cur_idx, cur_val, tree_single, flip_sign))
    return new_tree

def backpropagate(tree, node_indices, values, discount, flip):
    """
    Batched backprop: we vmap over the batch dimension of 'tree'.
    
    Inputs:
      tree: has shape (batch_size, max_nodes, ...)
      node_indices: (batch_size,) int
      values: (batch_size,) float
      discount: float scalar
      flip: bool scalar
    Returns:
      Updated 'tree' with shape (batch_size, max_nodes, ...)
    """
    return jax.vmap(
        _backprop_single,
        in_axes=(0, 0, 0, None, None)
    )(tree, node_indices, values, discount, flip)

@jax.jit
def _add_node_single(tree, parent_idx, action_from_parent, reward, child_hidden_state, child_prior):
    """
    Adds a node to a single tree (no batch index).
    Inputs have shape:
      - tree: single slice of TreeData (fields: (max_nodes, ...))
      - parent_idx: scalar
      - action_from_parent: scalar
      - reward: scalar
      - child_hidden_state: (hidden_size,)
      - child_prior: (num_actions,)
    """
    new_node_idx = tree.next_node_index

    tree = tree._replace(
        parent_idx=tree.parent_idx.at[new_node_idx].set(parent_idx),
        action_from_parent=tree.action_from_parent.at[new_node_idx].set(action_from_parent),
        children_idx=tree.children_idx.at[parent_idx, action_from_parent].set(new_node_idx),
        children_prior=tree.children_prior.at[new_node_idx].set(child_prior),
        children_rewards=tree.children_rewards.at[parent_idx, action_from_parent].set(reward),
        hidden_states=tree.hidden_states.at[new_node_idx].set(child_hidden_state),
        next_node_index=new_node_idx + 1,
    )

    return tree, new_node_idx


def add_node(tree, parents, actions, rewards, child_hidden_states, child_priors):
    """
    Batched add_node.
    Inputs:
      - tree: batched TreeData
      - parents, actions, rewards: (batch_size,)
      - child_hidden_states: (batch_size, hidden_size)
      - child_priors: (batch_size, num_actions)
    Returns:
      - updated_tree: batched TreeData
      - new_node_indices: (batch_size,)
    """
    return jax.vmap(_add_node_single)(
        tree, parents, actions, rewards, child_hidden_states, child_priors
    )

def add_and_backprop(tree, parents, actions, rewards, child_hidden_states, child_priors, values, discount, flip=True):
    """
    Batched combined add-node and backpropagation.
    
    Args:
      tree: Batched TreeData with shape (batch_size, max_nodes, ...)
      parents: (batch_size,) parent node indices
      actions: (batch_size,) actions taken from the parents
      rewards: (batch_size,) reward for each action
      child_hidden_states: (batch_size, hidden_size) new hidden states for added nodes
      child_priors: (batch_size, num_actions) new policy priors for added nodes
      values: (batch_size,) evaluation values to backpropagate from the new nodes
      discount: float scalar discount factor
      flip: bool scalar; if True, flip the sign at each level (for two-player games)
    
    Returns:
      A tuple (updated_tree, new_node_indices) where:
         - updated_tree is the batched TreeData after performing add and backprop.
         - new_node_indices is an array of shape (batch_size,) containing the new node indices.
    """
    def single_fn(tree_single, parent, action, reward, child_hs, child_prior, value):
        # Add a node to the single tree.
        tree_single, new_node_idx = _add_node_single(tree_single, parent, action, reward, child_hs, child_prior)
        # Immediately backpropagate from the newly added node.
        tree_single = _backprop_single(tree_single, new_node_idx, value, discount, flip)
        return tree_single, new_node_idx

    # vmap over the batch dimension for all batched inputs.
    return jax.vmap(single_fn, in_axes=(0, 0, 0, 0, 0, 0, 0))(
        tree, parents, actions, rewards, child_hidden_states, child_priors, values
    )
