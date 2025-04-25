# --- START OF FILE play_vs_agent.py ---

import jax
import jax.numpy as jnp
import pickle
import functools
import chex
import time

# Import necessary components from your project
from config import *
import nn_handler
import run_mcts
import run_game # For select_action
import tic_tac_toe_env as env

# --- Configuration (MUST MATCH TRAINING) ---
# Copy the exact same configuration values used during training
# Network Config
HIDDEN_SIZE = 128
ACTION_EMBED_SIZE = 16
REP_INTER_SIZE = 64
DYN_INTER_SIZE = 64
PRED_INTER_SIZE = 64

# MCTS Config0

NUM_SIMULATIONS = 20 # Use the same simulation count as training for fair comparison
C_PUCT = 1.0
C1 = 1.0
C2 = 1965   
DIRICHLET_ALPHA = 0.3 # Noise is not typically used during evaluation/play
DIRICHLET_EPSILON = 0.1 # Turn off noise for greedy play
DISCOUNT = 1.0
BACKUP_DISCOUNT = 1.0
TWO_PLAYER = True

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

# Tree Structure Config
MAX_NODES_TREE = NUM_SIMULATIONS * 2
tree_structure_config = TreeStructureConfig(
    hidden_size=HIDDEN_SIZE,
    max_nodes=MAX_NODES_TREE,
    num_actions=env.NUM_ACTIONS
)

# Action selection for agent (Greedy)
AGENT_TEMP = 0.25 # Set temperature to 0 for greedy action selection

# --- Helper Functions ---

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
        # Ensure params are JAX arrays (pickle might preserve numpy)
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

def play_game(agent_params: chex.ArrayTree, network: nn_handler.MuZeroNetwork, human_player: IDT = env.PLAYER_X):
    """Runs an interactive game session."""
    key = jax.random.PRNGKey(int(time.time())) # Seed with current time

    # Prepare network variables (assuming only params are needed)
    agent_variables = {'params': agent_params}

    # Bind network apply functions (must match main_ttt.py structure)
    @functools.partial(jax.jit, static_argnums=(3,))
    def network_apply_initial_fn(variables, obs, rngs_dict, network_instance):
        output = network_instance.apply(variables, obs, method=network_instance.initial_inference, rngs=rngs_dict)
        return output # Return only output

    @functools.partial(jax.jit, static_argnums=(4,))
    def network_apply_recurrent_fn(variables, hidden_state, action, rngs_dict, network_instance):
        output = network_instance.apply(variables, hidden_state, action, method=network_instance.recurrent_inference, rngs=rngs_dict)
        return output # Return only output

    # --- Modified apply functions for MCTS during play ---
    # MCTS expects functions that return (output, variables) tuple
    @functools.partial(jax.jit, static_argnums=(3,))
    def mcts_network_apply_initial_fn(variables, obs, rngs_dict, network_instance):
        output = network_instance.apply(variables, obs, method=network_instance.initial_inference, rngs=rngs_dict)
        return output, variables # Return unchanged variables for MCTS internal state

    @functools.partial(jax.jit, static_argnums=(4,))
    def mcts_network_apply_recurrent_fn(variables, hidden_state, action, rngs_dict, network_instance):
        output = network_instance.apply(variables, hidden_state, action, method=network_instance.recurrent_inference, rngs=rngs_dict)
        return output, variables # Return unchanged variables for MCTS internal state

    bound_initial_fn = functools.partial(mcts_network_apply_initial_fn, network_instance=network)
    bound_recurrent_fn = functools.partial(mcts_network_apply_recurrent_fn, network_instance=network)

    # MCTS Static Config (for run_mcts)
    mcts_static_config = {"hidden_size": HIDDEN_SIZE, "num_actions": env.NUM_ACTIONS, "max_nodes": MAX_NODES_TREE}

    # --- Game Start ---
    key, reset_key = jax.random.split(key)
    state, obs = env.reset(reset_key)
    done = False

    print("\n--- New Game ---")
    if human_player == env.PLAYER_X:
        print("You are Player X (starts first)")
    else:
        print("You are Player O")

    while not done:
        print_board(state.board)
        valid_mask = env.get_valid_mask(state)

        if state.current_player == human_player:
            # --- Human Turn ---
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

            mcts_input = run_mcts.MCTSInput(
                initial_network_variables=agent_variables, # Pass current agent variables
                root_observation=obs,
                root_valid_mask=valid_mask,
                mcts_config=mcts_config # Use config with epsilon=0
            )
            # Inside play_vs_agent.py -> play_game -> else (Agent turn) BEFORE MCTS call
            initial_pred_out, _ = mcts_network_apply_initial_fn(agent_variables, obs, None, network)
            print(f"Network initial value pred for current state: {initial_pred_out.value.item():.4f}")
            # ... then call run_mcts ...

            # Run MCTS - returns (policy, final_tree, final_variables)
            policy_probs, _, agent_variables = run_mcts.run_mcts(
                mcts_input=mcts_input,
                key=mcts_key,
                network_apply_initial_fn=bound_initial_fn,
                network_apply_recurrent_fn=bound_recurrent_fn,
                hidden_size=HIDDEN_SIZE,
                num_actions=env.NUM_ACTIONS,
                max_nodes=MAX_NODES_TREE
            )

            # Select action greedily
            action, _ = run_game.select_action(
                policy_probs=policy_probs,
                key=action_key, # Key is not used when temp=0
                valid_mask=valid_mask,
                temperature=AGENT_TEMP, # Greedy selection
                num_actions=env.NUM_ACTIONS
            )
            print(f"Agent chose action: {action.item()}")

        # Step environment
        key, step_key = jax.random.split(key)
        state, obs, reward, done, _ = env.step(step_key, state, action)

    # --- Game Over ---
    print("\n--- Game Over ---")
    print_board(state.board)
    if state.winner == human_player:
        print("Congratulations! You won!")
    elif state.winner == -human_player:
        print("The Agent won!")
    else:
        print("It's a draw!")

# --- Script Execution ---

if __name__ == "__main__":
    # 1. Load Parameters
    agent_params = load_params()

    if agent_params is not None:
        # 2. Initialize Network (like in main_ttt.py, but no randomness needed)
        # Create dummy observation for shape inference during network setup
        dummy_obs = jnp.zeros((env.OBS_DIM,), dtype=FDT)
        dummy_action = jnp.array(0, dtype=IDT)
        # Create network instance
        network = nn_handler.MuZeroNetwork(
                hidden_size=HIDDEN_SIZE,
                num_actions=env.NUM_ACTIONS,
                action_embedding_size=ACTION_EMBED_SIZE,
                representation_intermediate_size=REP_INTER_SIZE,
                dynamics_intermediate_size=DYN_INTER_SIZE,
                prediction_intermediate_size=PRED_INTER_SIZE
            )
        # Note: We don't need network.init here, as we are loading parameters.
        # We just need the network *instance* to call apply methods.

        # 3. Start Game
        play_game(agent_params, network, human_player=env.PLAYER_O) # You can change to PLAYER_O