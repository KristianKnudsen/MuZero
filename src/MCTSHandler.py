import tictaktoe as t
import TreeHandler as th
import jax
import jax.numpy as jnp

@jax.jit
def expand_node(tree, current_idx, state):
    has_children = th.has_children(tree, current_idx)
    
    # Check if there's enough space for all potential children
    has_space = (tree.next_node_index + tree.num_actions) <= tree.max_nodes
    
    # Only expand if both conditions are met: no children AND enough space
    should_expand = ~has_children & has_space
    
    # Get the action mask directly
    action_mask = tree.valid_actions_mask[current_idx]
    
    # Use fori_loop to iterate through all actions
    def add_children(tree_in):
        def body(i, tree_acc):
            is_valid = action_mask[i] == 1
            
            # Only add child if action is valid
            def add_child(_):
                child_state = t.make_move(state, i)
                child_action_mask = t.get_action_mask(child_state)
                new_tree, _ = th.add_node(tree_acc, current_idx, i, valid_actions=child_action_mask)
                return new_tree
            
            # Conditionally add child
            return jax.lax.cond(is_valid, add_child, lambda _: tree_acc, None)
        
        return jax.lax.fori_loop(0, tree.num_actions, body, tree_in)
    
    # Conditionally expand based on BOTH conditions
    return jax.lax.cond(should_expand, add_children, lambda t: t, tree)

def rollout(state, tree, max_steps=1000):
    current_idx = th.ROOT_INDEX
    terminal, reward = t.check_game_state(state)
    
    # Add a step counter to prevent infinite loops
    init_carry = (tree, state, current_idx, terminal, reward, 0)  # Last element is step counter
   
    def cond_fn(carry):
        _, _, _, terminal, _, steps = carry
        # Stop if terminal state or max steps reached
        return (~terminal) & (steps < max_steps)
   
    def body_fn(carry):
        tree, state, current_idx, terminal, reward, steps = carry
        
        tree = expand_node(tree, current_idx, state)
        best_action, best_child_idx = th.get_best_child(tree, current_idx, current_player=state[0], c_puct=1.4)
        is_valid_move = best_child_idx != current_idx
        
        next_state = jax.lax.cond(
            is_valid_move,
            lambda _: t.make_move(state, best_action),
            lambda _: state,
            None
        )
        
        next_idx = jax.lax.cond(
            is_valid_move, 
            lambda _: best_child_idx,
            lambda _: current_idx,
            None
        )
        
        next_terminal, next_reward = t.check_game_state(next_state)
        
        return tree, next_state, next_idx, next_terminal, next_reward, steps + 1
        
    tree, _, current_idx, _, reward, _ = jax.lax.while_loop(
        cond_fun=cond_fn, 
        body_fun=body_fn, 
        init_val=init_carry
    )
    
    return tree, current_idx, reward

def backpropagate(tree, node_idx, reward):
    init_carry = (tree, node_idx)
    
    def cond_fn(carry):
        _, current_idx = carry
        return current_idx != th.NO_PARENT
    
    def body_fn(carry):
        tree, current_idx = carry
        tree = th.update_node_value(tree, current_idx, reward)
        next_idx = tree.parent_idx[current_idx]
        
        return tree, next_idx
    
    final_tree, _ = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    return final_tree

def mcts_search(state, nnp, state_size=10, max_nodes=100, max_steps=1000, num_rollouts=1000):
    # Initialize the tree
    tree = th.create_tree(max_nodes=max_nodes, hidden_size=state_size, num_actions=9)
    valid_actions = t.get_action_mask(state)
    tree = th.init_root(tree, root_valid_actions=valid_actions, state=state)
   
    # Define a single step function for fori_loop
    def rollout_step(i, tree):
        new_tree, node_idx, reward = rollout(state, tree, max_steps=max_steps)
        return backpropagate(new_tree, node_idx, reward)

    # Use JAX's fori_loop
    tree = jax.lax.fori_loop(
        0, num_rollouts, rollout_step, tree
    )
    
    root_children = tree.children_idx[th.ROOT_INDEX]
    valid_mask = tree.valid_actions_mask[th.ROOT_INDEX]
   
    visit_scores = jnp.where(
        (root_children > 0) & valid_mask,
        tree.node_visits[root_children],
        -jnp.inf
    )
   
    return jnp.argmax(visit_scores), tree