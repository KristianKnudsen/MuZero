# --- START OF FILE main_ttt.py ---

import jax
import jax.numpy as jnp
import optax # Import optimizer library
import functools
import chex
import time # For basic timing

# Import your modules
from config import *
import nn_handler
import ReplayBuffer
import run_game
import run_mcts
import tic_tac_toe_env as env # Import your TTT environment
import training # <<< Import the training module

# --- 1. Configuration ---

# Buffer Config
BUFFER_SIZE = 1000 # Increase buffer size for actual training
MAX_GAME_LEN_BUFFER = env.MAX_STEPS_IN_GAME + 1
buffer_config = ReplayBuffer.BufferConfig(
    buffer_size=BUFFER_SIZE,
    max_game_len=MAX_GAME_LEN_BUFFER,
    obs_dim=env.OBS_DIM,
    num_actions=env.NUM_ACTIONS
)

# Network Config (Small for TTT)
HIDDEN_SIZE = 128 # Slightly larger hidden size maybe
ACTION_EMBED_SIZE = 16
REP_INTER_SIZE = 64
DYN_INTER_SIZE = 64
PRED_INTER_SIZE = 64

# MCTS Config
NUM_SIMULATIONS = 25 # Maybe more simulations for better policy
C_PUCT = 1.0
C1 = 1.0
C2 = 19652.0
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPSILON = 0.1
DISCOUNT = 1.0 # N-step returns need discount if not 1.0
N_STEP_RETURN = 9  # How many steps for calculating value target
K_UNROLL_STEPS = 4 # How many steps to unroll network for loss

BACKUP_DISCOUNT = 1.0 # Typically 1.0 for backup in perfect info games
TWO_PLAYER = True

puct_config = PuctConfig(c1=jnp.array(C1, dtype=FDT), c2=jnp.array(C2, dtype=FDT))
dirichlet_config = DirichletConfig(dirichlet_alpha=jnp.array(DIRICHLET_ALPHA, dtype=FDT),
                                   dirichlet_epsilon=jnp.array(DIRICHLET_EPSILON, dtype=FDT))
backup_config = BackConfig(discount=jnp.array(BACKUP_DISCOUNT, dtype=FDT), two_player_game=TWO_PLAYER)

mcts_config = run_mcts.MCTSConfig(
    puct_config=puct_config,
    dirichlet_config=dirichlet_config,
    backup_config=backup_config,
    num_simulations=NUM_SIMULATIONS
)

# Tree Structure Config
MAX_NODES_TREE = NUM_SIMULATIONS + 1
tree_structure_config = TreeStructureConfig(
    hidden_size=HIDDEN_SIZE,
    max_nodes=MAX_NODES_TREE,
    num_actions=env.NUM_ACTIONS
)

# Episode Runner Config
MAX_STEPS_PER_EPISODE = env.MAX_STEPS_IN_GAME
ACTION_SELECT_TEMP = 0.7 # Keep sampling for exploration initially

runner_config = run_game.EpisodeRunnerConfig(
    mcts_config=mcts_config,
    max_steps_per_episode=MAX_STEPS_PER_EPISODE,
    action_select_temperature=ACTION_SELECT_TEMP # Python float
)

# --- Training Hyperparameters --- <<< NEW SECTION
NUM_TRAINING_STEPS = 100000
BATCH_SIZE = 10
LEARNING_RATE = 1e-3 # Starting learning rate
LOG_FREQ = 20 # How often to print loss

# --- 2. Initialization ---

main_key = jax.random.PRNGKey(42)
key, net_key, buffer_key, train_key = jax.random.split(main_key, 4)

# Network
print("Initializing Network...")
dummy_obs = jnp.zeros((env.OBS_DIM,), dtype=FDT)
network, initial_variables = nn_handler.init_network(
    key=net_key,
    hidden_size=HIDDEN_SIZE,
    num_actions=env.NUM_ACTIONS,
    dummy_observation=dummy_obs,
    action_embedding_size=ACTION_EMBED_SIZE,
    rep_inter_size=REP_INTER_SIZE,
    dyn_inter_size=DYN_INTER_SIZE,
    pred_inter_size=PRED_INTER_SIZE
)
# Separate params for optimizer, keep track of full variables for network calls
current_variables = initial_variables # This holds 'params' and potentially other state
print("Network Initialized.")

# Optimizer <<< NEW
print("Initializing Optimizer...")
optimizer = optax.adam(learning_rate=LEARNING_RATE)
opt_state = optimizer.init(current_variables['params']) # Initialize with network parameters
print("Optimizer Initialized.")

# Replay Buffer
print("Initializing Replay Buffer...")
replay_buffer = ReplayBuffer.create_replay_buffer(buffer_config)
print(f"Buffer Initialized. Current size: {replay_buffer.current_size.item()}")

# --- 3. Prepare Functions ---

# Network Apply Functions (assuming no mutable state during inference/loss calc for now)
@functools.partial(jax.jit, static_argnums=(3,))
def network_apply_initial_fn(variables, obs, rngs_dict, network_instance):
    output = network_instance.apply(variables, obs, method=network_instance.initial_inference, rngs=rngs_dict)
    return output, variables # Return unchanged variables

@functools.partial(jax.jit, static_argnums=(4,))
def network_apply_recurrent_fn(variables, hidden_state, action, rngs_dict, network_instance):
    output = network_instance.apply(variables, hidden_state, action, method=network_instance.recurrent_inference, rngs=rngs_dict)
    return output, variables # Return unchanged variables

bound_initial_fn = functools.partial(network_apply_initial_fn, network_instance=network)
bound_recurrent_fn = functools.partial(network_apply_recurrent_fn, network_instance=network)

# MCTS Static Config
mcts_static_config = {"hidden_size": HIDDEN_SIZE, "num_actions": env.NUM_ACTIONS, "max_nodes": MAX_NODES_TREE}

# Environment Functions
env_reset_fn = env.reset
env_step_fn = env.step
env_get_valid_mask_fn = env.get_valid_mask

# --- 4. Training Loop --- <<< NEW/MODIFIED SECTION

print("\n--- Starting Training Loop ---")
start_time = time.time()

for step in range(NUM_TRAINING_STEPS):
    # --- Acting/Data Collection ---
    key, run_key = jax.random.split(key)
    # Use the *current* network variables for acting
    replay_buffer, current_variables, key, episode_reward = run_game.run_episode_and_store(
        initial_buffer=replay_buffer,
        initial_network_variables=current_variables, # Pass the latest variables
        initial_key=run_key,
        runner_config=runner_config,
        env_reset_fn=env_reset_fn,
        env_step_fn=env_step_fn,
        env_get_valid_mask_fn=env_get_valid_mask_fn,
        network_apply_initial_fn=bound_initial_fn,
        network_apply_recurrent_fn=bound_recurrent_fn,
        buffer_config=buffer_config,
        mcts_static_config=mcts_static_config
    )

    # --- Sampling & Training ---
    if replay_buffer.current_size >= BATCH_SIZE+(BUFFER_SIZE//10):
        if step % LOG_FREQ == 0:
            key, sample_key, train_step_key = jax.random.split(key, 3)

            # Sample batch
            sampled_batch, _ = ReplayBuffer.sample(
                buffer=replay_buffer,
                key=sample_key,
                batch_size=BATCH_SIZE,
                unroll_steps=K_UNROLL_STEPS,
                n_step=N_STEP_RETURN,
                discount=DISCOUNT
            )

            assert isinstance(sampled_batch, ReplayBuffer.TrainingBatch)

            """print(sampled_batch.valid_mask)
            print(sampled_batch.observations_traj)
            print(sampled_batch.actions_traj)
            print('r', sampled_batch.target_rewards_traj)
            print('v', sampled_batch.target_values_traj)"""

            # Perform training step
            # Pass only params to train_step, as opt_state is based on params
            # The loss function internally uses the 'params' from the variable dict
            current_params = current_variables['params']
            new_params, new_opt_state, loss_value, loss_info, key = training.train_step(
                params=current_params,
                opt_state=opt_state,
                batch=sampled_batch,
                network=network, # Static network instance
                key=train_step_key,
                optimizer=optimizer # Static optimizer instance
            )

            # Update state
            # Create new variables dict with updated params (assuming no other state like batch_stats)
            current_variables = {'params': new_params}
            opt_state = new_opt_state

            # Logging
            end_time = time.time()
            steps_per_sec = LOG_FREQ / (end_time - start_time)
            print(f"Step: {step}, "
                    f"Buffer Size: {replay_buffer.current_size.item()}, "
                    f"Total Loss: {loss_info['total_loss']:.4f}, "
                    f"Policy: {loss_info['policy_loss']:.4f}, "
                    f"Value: {loss_info['value_loss']:.4f}, "
                    f"Reward: {loss_info['reward_loss']:.4f}, "
                    f"Steps/sec: {steps_per_sec:.2f}")
            start_time = time.time() # Reset timer

        elif step % LOG_FREQ == 0: # Log even if not training yet
            print(f"Step: {step}, Buffer Size: {replay_buffer.current_size.item()} (filling buffer...)")


print("\n--- Training Finished ---")

# --- END OF FILE main_ttt.py ---
if False:
    for o, a, lvidx, r in zip(replay_buffer.observations, replay_buffer.actions, replay_buffer.last_valid_index, replay_buffer.rewards):
        print('o', o)
        print('a', a)
        print('last valid index', lvidx)
        print('r', r)


import pickle # For simple saving

print("\n--- Saving final network parameters ---")
final_params_to_save = current_variables['params'] # Extract just the parameters

# Use jax.device_get to ensure data is on CPU before saving with pickle
final_params_cpu = jax.device_get(final_params_to_save)

save_path = "ttt_muzero_params.pkl"
with open(save_path, "wb") as f:
    pickle.dump(final_params_cpu, f)
print(f"Parameters saved to {save_path}")

# --- END of addition ---