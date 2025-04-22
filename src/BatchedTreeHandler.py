import jax
import jax.numpy as jnp
from typing import NamedTuple

ROOT_INDEX = 0
NO_PARENT = -1
UNVISITED = -1

# Note: Removed outdated batch_update comment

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
    # Ensure max_nodes is passed correctly
    return TreeData(
        node_visits=jnp.zeros((batch_size, max_nodes), dtype=jnp.int32),
        parent_idx=jnp.full((batch_size, max_nodes), NO_PARENT, dtype=jnp.int32),
        root_valid_actions=jnp.ones((batch_size, num_actions), dtype=jnp.int32), # Assume all valid initially
        action_from_parent=jnp.full((batch_size, max_nodes), UNVISITED, dtype=jnp.int32),
        children_idx=jnp.full((batch_size, max_nodes, num_actions), UNVISITED, dtype=jnp.int32),
        children_prior=jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.float32),
        children_q_values=jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.float32),
        children_rewards=jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.float32),
        children_visits=jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.int32),
        hidden_states=jnp.zeros((batch_size, max_nodes, hidden_size), dtype=jnp.float32),
        next_node_index=jnp.ones((batch_size,), dtype=jnp.int32) # Start index at 1 (0 is root)
    )

def reset_tree(tree: TreeData) -> TreeData:
    # Reset correctly, preserving shapes
    max_nodes = tree.parent_idx.shape[1]
    batch_size = tree.parent_idx.shape[0]
    hidden_size = tree.hidden_states.shape[-1]
    num_actions = tree.children_idx.shape[-1]

    return create_tree(batch_size, hidden_size, max_nodes, num_actions)


def init_root(tree, root_valid_actions, hidden_states, policy_logits, rng, d_noise, epsilon, alpha):
    mask = root_valid_actions.astype(jnp.float32)
    masked_logits = jnp.where(mask == 1, policy_logits, -jnp.inf)
    policy = jax.nn.softmax(masked_logits)

    # Ensure alpha has correct shape for broadcasting if needed, although ones works here
    alpha_vec = alpha * jnp.ones(policy.shape[-1])

    def add_noise(policy):
        noise = jax.random.dirichlet(rng, alpha_vec, shape=(policy.shape[0],))
        # Ensure noise respects mask before normalization
        noise = noise * mask
        noise_sum = noise.sum(axis=1, keepdims=True)
        # Avoid division by zero if mask is all zero (though unlikely for root)
        noise = jnp.where(noise_sum > 1e-8, noise / noise_sum, 0.0)

        noisy_policy = (1 - epsilon) * policy + epsilon * noise
        # Re-apply mask and normalize after adding noise
        noisy_policy = noisy_policy * mask
        noisy_policy_sum = noisy_policy.sum(axis=1, keepdims=True)
        noisy_policy = jnp.where(noisy_policy_sum > 1e-8, noisy_policy / noisy_policy_sum, 0.0)
        return noisy_policy

    policy = jax.lax.cond(d_noise, add_noise, lambda p: p, policy)

    tree = tree._replace(
        parent_idx=tree.parent_idx.at[:, ROOT_INDEX].set(NO_PARENT),
        root_valid_actions=root_valid_actions,
        hidden_states=tree.hidden_states.at[:, ROOT_INDEX].set(hidden_states),
        children_prior=tree.children_prior.at[:, ROOT_INDEX].set(policy),
        node_visits=tree.node_visits.at[:, ROOT_INDEX].set(0), # Explicitly set root visits to 0 initially
        action_from_parent=tree.action_from_parent.at[:, ROOT_INDEX].set(UNVISITED) # Root has no action from parent
    )
    return tree

@jax.jit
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

    # Use parent visits if available, otherwise sum child visits
    parent_visits = tree_single.node_visits[node_idx]
    total_visits = jnp.maximum(1, parent_visits) # Avoid sqrt(0), ensure positive denominator

    # UCB formula components
    pb_c = jnp.log((total_visits + c2 + 1.0) / c2) + c1 # Log term + c1
    pb_c = pb_c * jnp.sqrt(total_visits) / (1.0 + sa_visits) # Scale by sqrt(N)/(1+N(s,a))

    exploration = pb_c * p_values # Scale by prior
    ucb_scores = q_values + exploration # Q + U

    # Masking:
    # 1. Invalid actions (children_idx == UNVISITED)
    # 2. Root illegal actions (prior == 0, if root_valid_actions was used correctly in init_root)
    # It's generally safer to check if a child exists instead of relying only on prior
    child_exists_mask = (tree_single.children_idx[node_idx] != UNVISITED)
    # Combine with root valid actions mask if at root
    # Note: root_valid_actions is (B, A), tree_single needs (A,)
    # This logic assumes init_root correctly sets prior=0 for invalid root actions.
    is_root = (node_idx == ROOT_INDEX)
    # Check if node has been visited (parent_visits > 0) to allow selection of unvisited children
    # If parent hasn't been visited, all scores might be 0; allow selecting based on prior?
    # A common approach: Give unvisited children a very high score or Q_init value.
    # Let's stick to UCB score but ensure masking is correct.

    # Mask based on whether the child node *exists* (has been expanded before)
    # If child doesn't exist (UNVISITED), its score should be based on prior? Or handled by expansion?
    # UCB usually selects among *existing* children. If all children exist, it uses the formula.
    # If some are unvisited (index == UNVISITED), MCTS typically selects one of those to expand.
    # The current _ucb function assumes we select among *all* actions, relying on expansion later.

    # Mask based on valid actions AT ROOT ONLY (those with non-zero prior after noise)
    root_prior_mask = (tree_single.children_prior[ROOT_INDEX] > 0)
    final_mask = jax.lax.select(is_root, root_prior_mask, jnp.ones_like(ucb_scores, dtype=jnp.bool_))

    # Apply mask: set score to -inf for invalid/masked actions
    scores = jnp.where(final_mask, ucb_scores, -jnp.inf)

    # Handle case where all scores are -inf (e.g., no valid moves left)
    # Return a default action (e.g., 0) or handle this case upstream.
    best_action = jnp.argmax(scores)
    # If all are -inf, argmax returns 0. Check if the score at 0 is actually -inf.
    all_invalid = jnp.all(scores == -jnp.inf)
    # Choose action 0 if all invalid, otherwise the argmax.
    # Consider implications if action 0 itself is invalid. A more robust solution might involve returning an error code.
    return jax.lax.select(all_invalid, 0, best_action) # Return 0 if all invalid for now

@jax.jit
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
      leaf_node_idx: index of the node *from which* expansion should happen.
      action_final: action chosen *from* leaf_node_idx.
      new_expansion_bool: True if the chosen action leads to an unvisited node.
    """
    def cond_fn(carry):
        node_idx, depth, found_new, _ = carry
        # Continue if not found new AND depth < max_depth AND current node is not terminal (how to check?)
        # We assume rollout stops when a new node is found OR max depth reached.
        # Also stop if the current node has no valid children to explore further?
        # The UCB function returning action 0 for all invalid might cause issues here.
        # Add check: stop if child index is VISITED (not UNVISITED)
        action_chosen = _ucb_get_child_single(tree_single, node_idx, c1, c2)
        child_idx = tree_single.children_idx[node_idx, action_chosen]
        is_expanded = child_idx != UNVISITED

        cond1 = jnp.logical_and(is_expanded, ~found_new)
        # Combine the result with the third condition
        return jnp.logical_and(cond1, depth < max_depth)


    def body_fn(carry):
        node_idx, depth, found_new, _ = carry
        action_chosen = _ucb_get_child_single(tree_single, node_idx, c1, c2)
        child_idx = tree_single.children_idx[node_idx, action_chosen]

        # The condition loop ensures child_idx is not UNVISITED here.
        # We move to the existing child node.
        next_node = child_idx

        # Check if the *next* selected action from 'next_node' leads to unvisited
        next_action = _ucb_get_child_single(tree_single, next_node, c1, c2)
        next_child_idx = tree_single.children_idx[next_node, next_action]
        is_unexpanded_next = (next_child_idx == UNVISITED)

        # Mark found_new if the *next* step would be an expansion
        found_new = found_new | is_unexpanded_next

        # Return next_node (the one we arrived at) and the action taken *from* it (next_action)
        return (next_node, depth + 1, found_new, next_action)

    # Start at the root
    init_node_idx = ROOT_INDEX
    init_action = _ucb_get_child_single(tree_single, init_node_idx, c1, c2)
    init_child_idx = tree_single.children_idx[init_node_idx, init_action]
    init_found_new = (init_child_idx == UNVISITED)

    # Initial state for the loop
    init_carry = (init_node_idx, 0, init_found_new, init_action)

    # Run the loop to find the node *before* the expansion (or max depth)
    final_node_idx, _, final_found_new, final_action = jax.lax.while_loop(cond_fn, body_fn, init_carry)

    # If the loop never ran (e.g., root action was unexpanded), final_node_idx is ROOT_INDEX
    # leaf_node_idx is the node we are expanding *from*
    leaf_node_idx = final_node_idx
    leaf_hidden_state = tree_single.hidden_states[leaf_node_idx] # shape (hidden_size,)
    action_to_expand = final_action # Action taken *from* leaf_node_idx
    is_new_expansion = final_found_new # Whether this action leads to a new node

    # If the loop condition was immediately false (root action leads to unvisited)
    # the output of while_loop is the init_carry. Check this edge case.
    leaf_node_idx = jnp.where(init_found_new, init_node_idx, leaf_node_idx)
    action_to_expand = jnp.where(init_found_new, init_action, action_to_expand)
    is_new_expansion = jnp.where(init_found_new, init_found_new, is_new_expansion)
    leaf_hidden_state = tree_single.hidden_states[leaf_node_idx] # Re-fetch state based on corrected index

    return leaf_node_idx, leaf_hidden_state, action_to_expand, is_new_expansion

# JIT vmap of the single rollout
single_rollout = jax.vmap(
    _single_rollout_single,
    in_axes=(0, None, None, None)
)

@jax.jit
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
        # Stop if we reached the root OR the parent index is invalid (shouldn't happen if tree is built correctly)
        return jnp.logical_and(idx != ROOT_INDEX, idx != NO_PARENT)

    def body_fn(state):
        idx, val, t, sign = state

        # Gather parent & action
        par = t.parent_idx[idx]       # shape: ()
        act = t.action_from_parent[idx]  # shape: ()

        # Safety check: only update if parent and action are valid
        # This prevents issues if backprop starts from an improperly added node
        # or reaches an inconsistent state.
        valid_update = jnp.logical_and(par != NO_PARENT, act != UNVISITED)

        # Get old values IF valid
        old_sa_visits = t.children_visits[par, act]
        old_s_visits = t.node_visits[par]
        old_q = t.children_q_values[par, act]
        rew = t.children_rewards[par, act]

        # calculate updates
        new_sa_visits = old_sa_visits + 1
        new_s_visits = old_s_visits + 1
        prop_val = rew + discount * (sign * val) # Value to propagate up
        # Incremental Q update: Q_new = Q_old + (Value - Q_old) / N
        new_q = old_q + (prop_val - old_q) / new_sa_visits

        # Apply updates conditionally using jnp.where
        updated_children_visits = jnp.where(
            valid_update,
            t.children_visits.at[par, act].set(new_sa_visits),
            t.children_visits
        )
        updated_node_visits = jnp.where(
            valid_update,
            t.node_visits.at[par].set(new_s_visits),
            t.node_visits
        )
        updated_children_q_vals = jnp.where(
            valid_update,
            t.children_q_values.at[par, act].set(new_q),
            t.children_q_values
        )

        # rebuild the tree with updated arrays
        t = t._replace(
            children_visits=updated_children_visits,
            node_visits=updated_node_visits,
            children_q_values=updated_children_q_vals
        )

        # Flip sign for next level if flip=True
        next_sign = jnp.where(flip, -sign, sign)
        next_val = prop_val # Pass the propagated value up

        # Move to parent IF valid update happened, otherwise stay (should terminate loop)
        next_par = jnp.where(valid_update, par, NO_PARENT)

        return (next_par, next_val, t, next_sign)

    # run the while loop until we reach the root or an invalid state
    _, _, new_tree, _ = jax.lax.while_loop(cond_fn, body_fn, (cur_idx, cur_val, tree_single, flip_sign))

    # Also increment visit count for the starting node itself (leaf node)
    # This is often done *before* backpropagation starts. Let's add it here for completeness.
    start_node_visits = new_tree.node_visits[node_idx]
    new_tree = new_tree._replace(
        node_visits = new_tree.node_visits.at[node_idx].set(start_node_visits + 1)
    )

    return new_tree

# JIT vmap of the single backprop
backpropagate = jax.vmap(
    _backprop_single,
    in_axes=(0, 0, 0, None, None)
)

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
    max_nodes = tree.parent_idx.shape[0] # Get max_nodes from actual array shape

    # --- DEBUG Assertion ---
    # Use jax.debug.print for assertions inside JITted code if needed,
    # standard assert works if JIT is disabled or for host-side checks.
    # assert new_node_idx < max_nodes, f"Tree overflow: new_node_idx={new_node_idx}, max_nodes={max_nodes}"
    # Using lax.cond to handle potential overflow gracefully (e.g., return unchanged tree or error code)
    # For simplicity, we'll assume overflow doesn't happen or is handled upstream.
    # Consider adding jax.debug.callback for more complex assertions/logging within JIT.

    # Check for potential overflow before updating
    can_add = new_node_idx < max_nodes

    # Create potentially updated tree parts (avoids modifying original if overflow)
    next_parent_idx = tree.parent_idx.at[new_node_idx].set(parent_idx)
    next_action_from_parent = tree.action_from_parent.at[new_node_idx].set(action_from_parent)
    next_children_idx = tree.children_idx.at[parent_idx, action_from_parent].set(new_node_idx)
    next_children_prior = tree.children_prior.at[new_node_idx].set(child_prior)
    next_children_rewards = tree.children_rewards.at[parent_idx, action_from_parent].set(reward)
    next_hidden_states = tree.hidden_states.at[new_node_idx].set(child_hidden_state)
    next_node_index_val = new_node_idx + 1

    # Conditionally apply updates
    tree = tree._replace(
        parent_idx=jnp.where(can_add, next_parent_idx, tree.parent_idx),
        action_from_parent=jnp.where(can_add, next_action_from_parent, tree.action_from_parent),
        children_idx=jnp.where(can_add, next_children_idx, tree.children_idx),
        children_prior=jnp.where(can_add, next_children_prior, tree.children_prior),
        children_rewards=jnp.where(can_add, next_children_rewards, tree.children_rewards),
        hidden_states=jnp.where(can_add, next_hidden_states, tree.hidden_states),
        next_node_index=jnp.where(can_add, next_node_index_val, tree.next_node_index),
        # Initialize new node's visits to 0
        node_visits=jnp.where(can_add, tree.node_visits.at[new_node_idx].set(0), tree.node_visits)
    )

    # Return the index that was *attempted* to be added.
    # Upstream logic might need to check if tree.next_node_index actually incremented.
    return tree, new_node_idx


# JIT vmap of the single add_node
add_node = jax.vmap(_add_node_single, in_axes=(0, 0, 0, 0, 0, 0))


def add_and_backprop(tree, parents, actions, rewards, child_hidden_states, child_priors, values, discount, flip=True):
    """
    Batched combined add-node and backpropagation. Optimized for less overhead.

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

    # --- Step 1: Batched Node Addition ---
    new_node_indices = tree.next_node_index
    max_nodes = tree.parent_idx.shape[1]
    batch_size = tree.parent_idx.shape[0]
    can_add = new_node_indices < max_nodes
    effective_new_indices = jnp.where(can_add, new_node_indices, -1) # Use -1 for invalid index if overflow

    # Prepare indices for batched updates (scatter)
    batch_indices = jnp.arange(batch_size)

    # Update parent_idx, action_from_parent, hidden_states, children_prior for the new nodes
    next_parent_idx = tree.parent_idx.at[batch_indices, effective_new_indices].set(
        jnp.where(can_add, parents, tree.parent_idx[batch_indices, effective_new_indices])
    )
    next_action_from_parent = tree.action_from_parent.at[batch_indices, effective_new_indices].set(
        jnp.where(can_add, actions, tree.action_from_parent[batch_indices, effective_new_indices])
    )
    next_hidden_states = tree.hidden_states.at[batch_indices, effective_new_indices].set(
         jnp.where(can_add[:, None], child_hidden_states, tree.hidden_states[batch_indices, effective_new_indices]) # Need broadcasting for hidden_states
    )
    next_children_prior = tree.children_prior.at[batch_indices, effective_new_indices].set(
         jnp.where(can_add[:, None], child_priors, tree.children_prior[batch_indices, effective_new_indices]) # Need broadcasting for priors
    )
    # Initialize new node visits to 0
    next_node_visits = tree.node_visits.at[batch_indices, effective_new_indices].set(
        jnp.where(can_add, 0, tree.node_visits[batch_indices, effective_new_indices])
    )

    # Update children_idx, children_rewards, children_visits for the parent nodes
    next_children_idx = tree.children_idx.at[batch_indices, parents, actions].set(
        jnp.where(can_add, effective_new_indices, tree.children_idx[batch_indices, parents, actions])
    )
    next_children_rewards = tree.children_rewards.at[batch_indices, parents, actions].set(
        jnp.where(can_add, rewards, tree.children_rewards[batch_indices, parents, actions])
    )
    # Child visits (N(p,a)) are updated during backprop, not here.
    # Child Q values (Q(p,a)) are updated during backprop.

    # Update next_node_index
    next_node_index_val = tree.next_node_index + can_add.astype(jnp.int32)

    # Create intermediate tree state after addition
    tree_after_add = tree._replace(
        parent_idx=next_parent_idx,
        action_from_parent=next_action_from_parent,
        children_idx=next_children_idx,
        children_prior=next_children_prior,
        children_rewards=next_children_rewards,
        hidden_states=next_hidden_states,
        next_node_index=next_node_index_val,
        node_visits=next_node_visits # Includes setting new node visit to 0
    )

    # --- Step 2: Batched Backpropagation ---
    # Backpropagate from the *newly added* node index (effective_new_indices)
    # Only backprop if the node was actually added (can_add is true)
    # We can pass the 'values' directly. The backprop function handles the propagation logic.
    # Need to handle the case where can_add is false for some elements in the batch.
    # The vmapped _backprop_single handles this via its internal checks (par != NO_PARENT).
    # We need to pass the correct starting node index.
    start_backprop_idx = effective_new_indices

    # Call the vmapped backpropagation function
    final_tree = backpropagate(
        tree_after_add, start_backprop_idx, values, discount, flip
    )

    # The node visit count for the new node itself should be incremented *after* adding
    # and *before* starting the main backprop loop up the parents.
    # The current backprop implementation increments the start node visit at the end.

    return final_tree, new_node_indices # Return original attempted indices