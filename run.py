from tictaktoe import TicTacToe as t
import TreeHandler as th
import jax
import jax.numpy as jnp

def rollout(state, tree: th.TreeData, c_val=1.4):
    current_idx = th.ROOT_INDEX
    while(True):
        terminal, reward = t.check_game_state(state)
        if terminal:
            return tree, current_idx, reward

        if tree.next_node_index >= tree.max_nodes - tree.num_actions:
            return tree, current_idx, tree.node_values[current_idx]

        valid_actions = t.action_mask_to_indices(tree.valid_actions_mask[current_idx])

        if not th.has_children(tree, current_idx):
            for action in valid_actions:
                child_state = t.make_move(state, action)
                child_action_mask = t.get_action_mask(child_state)
                tree, _ = th.add_node(tree, current_idx, action, valid_actions=child_action_mask)

        best_action, best_child_idx = th.get_best_child(tree, current_idx, c_puct=c_val)
        state = t.make_move(state, best_action)
        current_idx = best_child_idx

def backpropagate(tree, node_idx, reward):
    current_idx = node_idx
    
    while current_idx != th.NO_PARENT:
        # Update current node using your function
        tree = th.update_node_value(tree, current_idx, reward)
        
        # Move to parent
        current_idx = tree.parent_idx[current_idx]

    return tree

def mcts_search(state, num_rollouts=50):
    # Initialize the tree
    tree = th.create_tree(max_nodes=10000, num_actions=9)
    valid_actions = t.get_action_mask(state)
    tree = th.init_root(tree, valid_actions=valid_actions)
    
    # Perform rollouts
    for i in range(num_rollouts):
        # Simulate a complete episode
        # print("Rollout;", i)
        tree, node_idx, reward = rollout(state, tree)
        tree = backpropagate(tree, node_idx, reward)
    
    best_action = jnp.argmax(tree.node_visits[1:10])
    
    return best_action

def run():
    state = t.generate_state()

    while True:
        t.print_board(state)
        terminal, reward = t.check_game_state(state)
        if terminal:
            return
        best_action = mcts_search(state)
        print("best action:", best_action)
        state = t.make_move(state, best_action)

if __name__ == "__main__":
    run()