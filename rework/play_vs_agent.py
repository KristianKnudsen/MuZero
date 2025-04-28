# --- START OF FILE play_vs_agent.py ---

import jax
import jax.numpy as jnp
import pickle
import functools
import chex
import time

# Import necessary components from your project
from config import *
# Ensure NetworkOutputInitial and NetworkOutputRecurrent are imported
from nn_handler import MuZeroNetwork, NetworkOutputInitial, NetworkOutputRecurrent
import nn_handler
import run_mcts
import run_game # For select_action
import tic_tac_toe_env as env

# --- Configuration (MUST MATCH TRAINING) ---
# (Configuration remains the same)
HIDDEN_SIZE = 128
ACTION_EMBED_SIZE = 16
REP_INTER_SIZE = 64
DYN_INTER_SIZE = 64
PRED_INTER_SIZE = 64
NUM_SIMULATIONS = 20
C_PUCT = 1.0
C1 = 1.0
C2 = 1965
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.0 # <<< Turn off noise for greedy play during evaluation
DISCOUNT = 1.0
BACKUP_DISCOUNT = 1.0
TWO_PLAYER = True
MAX_NODES_TREE = NUM_SIMULATIONS * 2
AGENT_TEMP = 0.0 # <<< Set temperature to 0 for greedy action selection


puct_config = PuctConfig(c1=jnp.array(C1, dtype=FDT), c2=jnp.array(C2, dtype=FDT))
dirichlet_config = DirichletConfig(dirichlet_alpha=jnp.array(DIRICHLET_ALPHA, dtype=FDT),
                                   dirichlet_epsilon=jnp.array(DIRICHLET_EPSILON, dtype=FDT)) # Epsilon=0
backup_config = BackConfig(discount=jnp.array(BACKUP_DISCOUNT, dtype=FDT), two_player_game=TWO_PLAYER)

mcts_config = run_mcts.MCTSConfig(
    puct_config=puct_config,
    dirichlet_config=dirichlet_config, # Pass config with epsilon=0
    backup_config=backup_config,
    num_simulations=NUM_SIMULATIONS
)

tree_structure_config = TreeStructureConfig(
    hidden_size=HIDDEN_SIZE,
    max_nodes=MAX_NODES_TREE,
    num_actions=env.NUM_ACTIONS
)


# --- Helper Functions ---
# (print_board, load_params remain the same)
def print_board(board: chex.Array):
    """Prints the Tic-Tac-Toe board."""
    print("-" * 13)
    for r in range(env.BOARD_SIZE):
        row_str = "| "
        for c in range(env.BOARD_SIZE):
            val = board[r, c]
            mark = " "
            if val == env.PLAYER_X:
                mark = "X"
            elif val == env.PLAYER_O:
                mark = "O"
            row_str += f"{mark} | "
        print(row_str)
        print("-" * 13)

def load_params(path="ttt_muzero_params.pkl"):
    """Loads network parameters from a pickle file."""
    try:
        with open(path, "rb") as f:
            params = pickle.load(f)
        params = jax.tree_util.tree_map(jnp.asarray, params)
        print(f"Successfully loaded parameters from {path}")
        return params
    except FileNotFoundError:
        print(f"Error: Parameter file not found at {path}")
        print("Please train the agent first using main_ttt.py")
        return None
    except Exception as e:
        print(f"Error loading parameters: {e}")
        return None

# --- Main Play Function ---

def play_game(agent_params: chex.ArrayTree, network: MuZeroNetwork, human_player: IDT = env.PLAYER_X):
    """Runs an interactive game session."""
    key = jax.random.PRNGKey(int(time.time())) # Seed with current time
    agent_variables = {'params': agent_params} # Assuming only params needed

    # --- Define bound network functions ---
    # Initial Inference Function (h -> f) - Returns output struct
    @functools.partial(jax.jit, static_argnames=("network_instance",))
    def apply_initial_inference(variables, obs, rngs_dict, network_instance):
        # No mutable state needed for inference typically
        output = network_instance.apply(variables, obs, method=network_instance.initial_inference, rngs=rngs_dict)
        return output

    # Recurrent Inference Function (g -> f) - Returns output struct
    @functools.partial(jax.jit, static_argnames=("network_instance",))
    def apply_recurrent_inference(variables, hidden_state, action, rngs_dict, network_instance):
         # No mutable state needed for inference typically
        output = network_instance.apply(variables, hidden_state, action, method=network_instance.recurrent_inference, rngs=rngs_dict)
        return output

    # --- Modified apply functions specifically for MCTS internal calls ---
    # These need to return (output, updated_variables) even if variables don't change
    @functools.partial(jax.jit, static_argnames=("network_instance",))
    def mcts_apply_initial(variables, obs, rngs_dict, network_instance):
        output = network_instance.apply(variables, obs, method=network_instance.initial_inference, rngs=rngs_dict)
        return output, variables # Return unchanged variables

    @functools.partial(jax.jit, static_argnames=("network_instance",))
    def mcts_apply_recurrent(variables, hidden_state, action, rngs_dict, network_instance):
        output = network_instance.apply(variables, hidden_state, action, method=network_instance.recurrent_inference, rngs=rngs_dict)
        return output, variables # Return unchanged variables

    # Bind the instance to the functions
    bound_initial_fn = functools.partial(apply_initial_inference, network_instance=network)
    bound_recurrent_fn = functools.partial(apply_recurrent_inference, network_instance=network)
    bound_mcts_initial_fn = functools.partial(mcts_apply_initial, network_instance=network)
    bound_mcts_recurrent_fn = functools.partial(mcts_apply_recurrent, network_instance=network)

    # --- vmap the recurrent function for batch prediction ---
    # Signature: (variables, hidden_state, action, rngs_dict)
    # We want to map over the 'action' argument (position 2 in the bound func signature)
    # out_axes=0 means stack the NetworkOutputRecurrent results
    vmapped_recurrent_fn = jax.vmap(
        bound_recurrent_fn, in_axes=(None, None, 0, None), out_axes=0
    )

    # --- Game Start ---
    key, reset_key = jax.random.split(key)
    state, obs = env.reset(reset_key)
    done = False

    print("\n--- New Game ---")
    if human_player == env.PLAYER_X: print("You are Player X (starts first)")
    else: print("You are Player O")

    while not done:
        print_board(state.board)
        valid_mask = env.get_valid_mask(state)

        if state.current_player == human_player:
            # --- Human Turn ---
            # (Input handling remains the same)
            print("Your turn.")
            action = -1
            while action < 0:
                try:
                    move = input(f"Enter move (0-8): ")
                    action = int(move)
                    if not (0 <= action < env.NUM_ACTIONS):
                        print("Invalid input. Move must be between 0 and 8.")
                        action = -1
                    elif not valid_mask[action]:
                        print("Invalid move. That square is already taken.")
                        action = -1
                except ValueError:
                    print("Invalid input. Please enter a number.")
                    action = -1
            action = jnp.array(action, dtype=IDT)

        else:
            # --- Agent Turn ---
            print("Agent's turn...")
            key, mcts_key, action_key = jax.random.split(key, 3)

            # 1. Get Initial Hidden State and Value Prediction
            # Use bound_initial_fn which returns only the output struct
            initial_pred_out: nn_handler.NetworkOutputInitial = bound_initial_fn(agent_variables, obs, None)
            initial_hidden_state = initial_pred_out.hidden_state
            print(f"Network initial value pred v(s_t): {initial_pred_out.value.item():.4f}")

            # 2. Get Reward Predictions for all actions using vmap
            all_actions = jnp.arange(env.NUM_ACTIONS, dtype=IDT)
            # Call the vmapped recurrent function
            batch_recurrent_out: nn_handler.NetworkOutputRecurrent = vmapped_recurrent_fn(
                agent_variables, initial_hidden_state, all_actions, None
            )
            all_reward_preds = batch_recurrent_out.reward # Shape: [num_actions]
            # Also get next value predictions if desired
            # all_next_value_preds = batch_recurrent_out.value

            # 3. Print Reward Predictions for Valid Actions
            print("Network predicted rewards r(s_t, a) for valid actions:")
            reward_preds_str = "  "
            for a in range(env.NUM_ACTIONS):
                if valid_mask[a]:
                    reward_preds_str += f"Action {a}: {all_reward_preds[a].item():.3f} | "
            print(reward_preds_str)

            # 4. Run MCTS
            mcts_input = run_mcts.MCTSInput(
                initial_network_variables=agent_variables,
                root_observation=obs,
                root_valid_mask=valid_mask,
                mcts_config=mcts_config
            )
            policy_probs, _, agent_variables = run_mcts.run_mcts(
                mcts_input=mcts_input,
                key=mcts_key,
                # Pass the MCTS-specific apply functions now
                network_apply_initial_fn=bound_mcts_initial_fn,
                network_apply_recurrent_fn=bound_mcts_recurrent_fn,
                hidden_size=HIDDEN_SIZE,
                num_actions=env.NUM_ACTIONS,
                max_nodes=MAX_NODES_TREE
            )

            # 5. Select action greedily based on MCTS policy
            action, _ = run_game.select_action(
                policy_probs=policy_probs,
                key=action_key,
                valid_mask=valid_mask,
                temperature=AGENT_TEMP, # Should be 0 for greedy
                num_actions=env.NUM_ACTIONS
            )
            print(f"Agent chose action: {action.item()}")

        # Step environment
        key, step_key = jax.random.split(key)
        state, obs, reward, done, _ = env.step(step_key, state, action)

    # --- Game Over ---
    # (Game over printing remains the same)
    print("\n--- Game Over ---")
    print_board(state.board)
    if state.winner == human_player: print("Congratulations! You won!")
    elif state.winner == -human_player: print("The Agent won!")
    else: print("It's a draw!")


# --- Script Execution ---
if __name__ == "__main__":
    agent_params = load_params()
    if agent_params is not None:
        # Create network instance
        network = nn_handler.MuZeroNetwork(
                hidden_size=HIDDEN_SIZE,
                num_actions=env.NUM_ACTIONS,
                action_embedding_size=ACTION_EMBED_SIZE,
                representation_intermediate_size=REP_INTER_SIZE,
                dynamics_intermediate_size=DYN_INTER_SIZE,
                prediction_intermediate_size=PRED_INTER_SIZE
            )
        # Start Game
        play_game(agent_params, network, human_player=env.PLAYER_O) # Start as P1