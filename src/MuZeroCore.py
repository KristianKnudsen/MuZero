import jax
import jax.numpy as jnp
import jax.lax as lax
import optax
from flax import nnx  # The Flax NNX API.

import BatchedTreeHandler as bth
import NNHandler as nnh
import ReplayBufferHandler as rbh
import tictaktoe as game # Assuming this exists and works

from typing import NamedTuple, Dict, Tuple

# Keep ModelBundle for conceptual grouping, but pass GraphDef/State around
# (ModelBundle definition remains unchanged)
class ModelBundle(NamedTuple):
    r_model: nnx.Module # Representation
    p_model: nnx.Module # Prediction
    d_model: nnx.Module # Dynamics

# (ModelGraphDefs and ModelStates definitions remain unchanged)
class ModelGraphDefs(NamedTuple):
    r_graphdef: nnx.GraphDef
    p_graphdef: nnx.GraphDef
    d_graphdef: nnx.GraphDef

class ModelStates(NamedTuple):
    r_state: nnx.State
    p_state: nnx.State
    d_state: nnx.State


# (MuZeroConfig definition remains unchanged)
class MuZeroConfig(NamedTuple):
    batch_size: int
    hidden_size: int
    max_nodes: int
    action_dim: int
    discount: float
    epsilon: float
    alpha: float
    temperature: float
    flip: bool
    d_noise: bool
    max_depth: int # Max depth for MCTS rollout *within* simulation step
    c1: float
    c2: float
    # Training specific
    unroll_steps: int # K
    td_steps: int     # N
    learning_rate: float
    # lambda_: float # Removed lambda_


def create_games(batch_size: int) -> jnp.ndarray:
    """
    Create an array of Tic-Tac-Toe states with shape [batch_size, state_dim].
    """
    # Assuming tictaktoe.generate_state() returns a single state
    states = []
    for _ in range(batch_size):
      states.append(game.generate_state())
    return jnp.stack(states) # shape (batch_size, state_dim)


@jax.jit # Jit this if needed, it only operates on TreeData and RNG
def select_action_and_targets(tree: bth.TreeData,
                              rng_key: jnp.ndarray,
                              temperature: float):
    """
    Given a batched MCTS tree, compute the training targets and select an action.

    Returns:
        selected_actions: [batch_size]
        policy_target: [batch_size, num_actions] - Normalized root visit counts
        value_target: [batch_size] - Root value estimate (weighted avg of Q)
    """
    root_visits = tree.children_visits[:, bth.ROOT_INDEX, :]      # (B, A)
    root_q_values = tree.children_q_values[:, bth.ROOT_INDEX, :]  # (B, A)
    root_mask = tree.root_valid_actions.astype(jnp.bool_)         # (B, A) boolean mask

    # Policy target ~ normalized visit counts (ensure mask applied)
    masked_visits = jnp.where(root_mask, root_visits, 0)
    visit_sum = jnp.sum(masked_visits, axis=-1, keepdims=True) + 1e-8 # Avoid div by zero
    policy_target = masked_visits / visit_sum                      # (B, A)

    # Value target ~ sum of root Q-values weighted by the *calculated policy target*
    # Use Q-values only for valid actions
    masked_q = jnp.where(root_mask, root_q_values, 0.0)
    value_target = jnp.sum(masked_q * policy_target, axis=-1)  # (B,)

    # Sample action using temperature-scaled visits as logits
    # Add small epsilon to visits before log for numerical stability? Not strictly necessary if visit_sum has epsilon
    # Ensure logits for invalid actions are -inf
    logits = jnp.log(masked_visits + 1e-8) # Use masked_visits
    logits = logits / jnp.maximum(temperature, 1e-8) # Avoid div by zero temp
    logits = jnp.where(root_mask, logits, -jnp.inf)

    # Handle case where all valid actions have 0 visits -> sample uniformly from valid
    all_zero_visits = (visit_sum < 1e-7) # Check if sum is near zero
    uniform_logits = jnp.where(root_mask, 0.0, -jnp.inf) # Uniform over valid actions
    final_logits = jnp.where(all_zero_visits, uniform_logits, logits)

    keys = jax.random.split(rng_key, root_visits.shape[0]) # One key per batch element
    selected_actions = jax.vmap(jax.random.categorical)(keys, final_logits) # (B,)

    return selected_actions, policy_target, value_target

# This function should generally NOT be JITted directly due to the internal
# MCTS loop with potential state updates (though simple models are ok) and
# the complexity of loop-carried dependencies with the tree structure.
def simulate_mcts(
    games: jnp.ndarray,         # (batch_size, state_dim)
    n_rollouts: int,
    graphdefs: ModelGraphDefs,
    states: ModelStates, # Pass current states
    rng_key: jnp.ndarray,
    config: MuZeroConfig
) -> Tuple[bth.TreeData, ModelStates]: # Return updated states if necessary
    """
    Multi-step MCTS loop. Needs GraphDefs and States.
    Returns the final tree and potentially updated ModelStates.
    """
    # 1) Create & init the batched tree
    tree = bth.create_tree(
        batch_size=config.batch_size,
        hidden_size=config.hidden_size,
        max_nodes=config.max_nodes,
        num_actions=config.action_dim
    )

    # Get legal actions from environment
    legal_actions = jax.vmap(game.get_action_mask)(games)  # (B, A)

    # Initial inference (Representation + Prediction)
    # Pass GraphDefs and *current* States
    s0, v0, p_logits = nnh.infer_root(
        graphdefs.r_graphdef, states.r_state,
        graphdefs.p_graphdef, states.p_state,
        {'obs': games}
    )
    # Note: If infer_root updated states (e.g., BatchNorm), capture them here.
    # For now, assume states are only updated during training.

    rng_key, noise_key = jax.random.split(rng_key)
    tree = bth.init_root(
        tree,
        root_valid_actions=legal_actions,
        hidden_states=s0,
        policy_logits=p_logits,
        rng=noise_key,
        d_noise=config.d_noise,
        epsilon=config.epsilon,
        alpha=config.alpha
    )

    # Define the loop body function for MCTS rollouts
    def mcts_rollout_step(i, loop_carry):
        tree_inner, current_states_inner = loop_carry # Unpack carry

        # Select leaf node using UCB (single_rollout returns batch)
        # leafs: node index to expand *from*
        # actions: action selected *from* that leaf node
        # new_expansions: bool indicating if action leads to unvisited
        leafs, leaf_hidden_states, actions, new_expansions = bth.single_rollout(
                tree_inner,
                config.max_depth, # Pass as positional argument
                config.c1,        # Pass as positional argument
                config.c2         # Pass as positional argument
            )

        # Evaluate leaf node (Dynamics + Prediction) IF it's a new expansion
        # We need the state *of the expanded node* s_k, not leaf_hidden_states (which is s_{k-1})
        # Need to call dynamics and prediction based on leaf_hidden_states and selected action
        s_k, r_hat, p_k, v_k = nnh.step_hidden_state(
            graphdefs.d_graphdef, current_states_inner.d_state,
            graphdefs.p_graphdef, current_states_inner.p_state,
            {'s': leaf_hidden_states, 'a': actions}, # Use state *before* action, and the action
            config.action_dim
        )
        # Note: Capture updated d_state, p_state here if models were stateful.

        # Expand tree and backpropagate value
        # Add node using s_k, p_k. Backpropagate v_k starting from the new node.
        # The add_and_backprop function handles adding the node and then initiating backprop.
        tree_inner, _ = bth.add_and_backprop( # Use the combined function
            tree_inner,
            parents=leafs,         # Parent nodes (where expansion starts)
            actions=actions,       # Actions taken from parents
            rewards=r_hat,         # Predicted rewards for these actions
            child_hidden_states=s_k, # Hidden states of the *new* nodes
            child_priors=jax.nn.softmax(p_k), # Policy probabilities (softmax logits) for new nodes
            values=v_k,            # Values (v_k) to backpropagate *from* the new nodes
            discount=config.discount,
            flip=config.flip
        )

        # Check if expansion actually happened (tree might be full)
        # If tree is full, add_and_backprop might not add node, backprop logic needs care.
        # The updated add_and_backprop handles this internally.

        # Return the updated tree and potentially updated states
        return tree_inner, current_states_inner # Pass updated states through loop

    # Run the MCTS rollouts
    initial_carry = (tree, states) # Initial tree and model states
    tree, final_states = lax.fori_loop(0, n_rollouts, mcts_rollout_step, initial_carry)

    return tree, final_states


# This function orchestrates one step: MCTS -> Action -> Env Step -> Store Transition
# Generally not JITted due to sequential nature and potential env complexity.
def step_round(
    games_state: jnp.ndarray,    # Current game states (B, state_dim)
    terminated_flags: jnp.ndarray, # Whether games were terminated *before* this step (B,)
    replay_buffer: rbh.BatchedReplayBuffer, # Pass buffer to store data
    n_rollouts: int,
    graphdefs: ModelGraphDefs,
    states: ModelStates, # Pass current model states
    rng_key: jnp.ndarray,
    config: MuZeroConfig
) -> Tuple[jnp.ndarray, jnp.ndarray, rbh.BatchedReplayBuffer, ModelStates]: # Return next state, new termination, updated buffer, model states
    """
    Performs one round of MCTS, action selection, environment step, and data storage.
    """
    rng_key, mcts_key, action_key = jax.random.split(rng_key, 3)

    # --- MCTS Simulation ---
    # Run MCTS on the current game state (masking handled internally if needed)
    # Need to handle already terminated games - MCTS shouldn't run for them.
    # For simplicity, we run MCTS for all, but select actions/store data only for non-terminated.
    # A more optimized way would be to use `lax.cond` or select only active games.
    tree, states = simulate_mcts( # states might be updated here if models are stateful
        games_state, n_rollouts, graphdefs, states, mcts_key, config
    )

    # --- Action Selection & Target Generation ---
    selected_actions, policy_target, value_target = select_action_and_targets(
        tree, action_key, config.temperature
    )

    # --- Store Data (State before action, Action, Targets) ---
    # Store the observation *before* the action, the action taken, and the MCTS targets
    # Only store for games that were *not* terminated *before* this step.
    # The add_games_step function handles the terminated_masks internally.
    replay_buffer = rbh.add_games_step(
        replay_buffer,
        obs=games_state,               # State s_t
        actions_taken=selected_actions, # Action a_t
        rewards_received=jnp.zeros_like(value_target), # Placeholder, true reward comes after env step
        policies_target=policy_target, # Policy target pi_t for s_t
        values_target=value_target,    # Value target z_t for s_t (from MCTS root)
        terminated_masks=terminated_flags
    )

    # --- Environment Step ---
    # Only step environment for games that were not terminated before this step
    @jax.jit
    def make_move_masked(game_state, action, terminated):
        # If terminated, return original state, else make move
        return lax.select(
            terminated == 1,
            game_state,
            game.make_move(game_state, action)
        )

    @jax.jit
    def check_game_state_masked(game_state, already_terminated):
        # If already terminated, keep terminal flag and return 0 reward
        is_term, reward = game.check_game_state(game_state)
        new_terminated = jnp.where(already_terminated == 1, 1, is_term)
        new_reward = jnp.where(already_terminated == 1, 0, reward).astype(jnp.float32) # Ensure float32
        return new_terminated, new_reward

    # Apply actions to get next states
    next_games_state = jax.vmap(make_move_masked)(games_state, selected_actions, terminated_flags)

    # Check termination and get rewards for the *new* states
    next_terminated_flags, rewards = jax.vmap(check_game_state_masked)(next_games_state, terminated_flags)

    # --- Update Rewards in Buffer ---
    # The stored transition now needs the reward r_{t+1} that resulted from action a_t
    # We need to update the reward field for the step we just added.
    # This requires knowing the exact buffer indices, managed by add_games_step.
    # Let's modify add_games_step to return indices or modify the buffer update logic.
    # **Correction:** The current ReplayBufferHandler stores r_{t+1} along with s_t, a_t, pi_t, z_t.
    # So, we should pass the `rewards` calculated *after* the env step to `add_games_step`.

    # Let's refactor: Store transition *after* env step.
    # Store (s_t, a_t, r_{t+1}, pi_t, z_t) where targets pi_t, z_t belong to s_t.

    replay_buffer_updated = rbh.add_games_step(
        replay_buffer, # Pass the buffer *before* the step
        obs=games_state,             # State s_t
        actions_taken=selected_actions, # Action a_t
        rewards_received=rewards,      # Reward r_{t+1} received *after* a_t
        policies_target=policy_target, # Policy target pi_t for s_t
        values_target=value_target,    # Value target z_t for s_t
        terminated_masks=terminated_flags # Mask for s_t
    )

    return next_games_state, next_terminated_flags, replay_buffer_updated, states

# Main loop for generating game data - Generally not JITted
def simulate_games_batch(
    n_rollouts: int,
    graphdefs: ModelGraphDefs,
    states: ModelStates, # Pass current states
    rng_key: jnp.ndarray,
    config: MuZeroConfig,
    max_steps_per_game: int # Safety break
) -> Tuple[rbh.BatchedReplayBuffer, ModelStates]: # Return buffer *filled with this batch* and potentially updated states
    """
    Runs one full batch of games, each until done, returning transitions and final model states.
    """
    # Initialize buffer for this batch only (conceptually)
    # In practice, we might pass a large buffer and fill one 'slot'
    replay_buffer = rbh.create_batched_replay_buffer(
        batch_size=config.batch_size,
        buffer_size=1, # Buffer holds just this one batch of games
        max_game_len=max_steps_per_game, # Use max_steps as max_game_len
        obs_dim=game.STATE_DIM,
        num_actions=config.action_dim
    )

    games_state = create_games(config.batch_size)
    terminated_flags = jnp.zeros(config.batch_size, dtype=jnp.int32)
    step_count = 0

    # Loop while any game in the batch is not terminated AND step count is within limit
    while jnp.any(terminated_flags == 0) and step_count < max_steps_per_game:
        current_games = games_state
        current_terminated = terminated_flags # Flags *before* the step

        rng_key, step_key = jax.random.split(rng_key)

        # Perform one round: MCTS, action selection, env step, storage
        (next_games_state,
         next_terminated_flags,
         replay_buffer, # Buffer is updated internally
         states # Model states might be updated if models are stateful
         ) = step_round(
            current_games,
            current_terminated,
            replay_buffer, # Pass the buffer to be updated
            n_rollouts,
            graphdefs,
            states, # Pass current model states
            step_key,
            config
        )

        # Update game state and termination flags for the next iteration
        games_state = next_games_state
        terminated_flags = next_terminated_flags
        step_count += 1

        # Optional: Print progress
        # print(f"Step {step_count}, Terminated: {jnp.sum(terminated_flags)}/{config.batch_size}")

    # --- Finalize Buffer Indices ---
    # Mark the end of games for each batch element
    final_steps = replay_buffer.current_game_step - 1 # Index of the last step added
    for b_idx in range(config.batch_size):
         # Use the final step count (index of last move) for this game
         # Ensure final_steps[b_idx] is used correctly
         replay_buffer = rbh.end_game_batch_element(replay_buffer, b_idx, final_steps[b_idx])

    # Return the buffer containing the completed games and the final model states
    return replay_buffer, states


# This function manages filling a larger replay buffer over multiple game batches.
# It's primarily host-side logic, not JITted.
def fill_replay_buffer(
    n_game_batches_to_generate: int, # How many batches of games to simulate
    replay_buffer_capacity: int, # Total number of *games* (not batches) the buffer can hold
    buffer_save_path: str, # Where to save the buffer (optional)
    n_rollouts: int,
    graphdefs: ModelGraphDefs,
    states: ModelStates, # Initial model states
    rng_key: jnp.ndarray,
    config: MuZeroConfig,
    max_game_len: int, # Max length of a single game episode
) -> ModelStates: # Return final model states
    """
    Simulates multiple batches of games and stores them in a potentially large buffer.
    Handles buffer management (overwriting old batches).
    """
    # Calculate buffer dimensions based on game capacity
    batch_size = config.batch_size
    buffer_size_in_batches = replay_buffer_capacity // batch_size # How many full batches fit

    print(f"Initializing Replay Buffer: Capacity={replay_buffer_capacity} games ({buffer_size_in_batches} batches of size {batch_size}).")

    # Create the main replay buffer
    main_replay_buffer = rbh.create_batched_replay_buffer(
        batch_size=batch_size,
        buffer_size=buffer_size_in_batches,
        max_game_len=max_game_len,
        obs_dim=game.STATE_DIM,
        num_actions=config.action_dim
    )
    # last_game_idx now tracks the *next batch index to write to* for each slot
    main_replay_buffer = main_replay_buffer._replace(last_game_idx=jnp.zeros((batch_size,), dtype=jnp.int32))

    # Simulation loop
    for i in range(n_game_batches_to_generate):
        print(f"--- Generating Game Batch {i+1}/{n_game_batches_to_generate} ---")
        rng_key, game_batch_key = jax.random.split(rng_key)

        # Simulate one batch of games
        simulated_batch_buffer, states = simulate_games_batch(
            n_rollouts,
            graphdefs,
            states, # Pass current states, get updated states back
            game_batch_key,
            config,
            max_game_len
        )

        # --- Copy data from simulated_batch_buffer to main_replay_buffer ---
        # Determine the target batch index in the main buffer (handle wrap-around)
        target_batch_slot_indices = main_replay_buffer.last_game_idx % buffer_size_in_batches

        # Copy fields - requires careful indexing [batch_idx, target_slot, :, :]
        # This assumes simulate_games_batch returns a buffer with buffer_size=1
        # Need to copy slice [:, 0, :, ...] from simulated to [:, target_slot, :, ...] in main
        # JAX updates are functional, so we build the new main buffer state piece by piece

        new_obs = main_replay_buffer.observations.at[jnp.arange(batch_size), target_batch_slot_indices].set(simulated_batch_buffer.observations[:, 0])
        new_act = main_replay_buffer.actions.at[jnp.arange(batch_size), target_batch_slot_indices].set(simulated_batch_buffer.actions[:, 0])
        new_rew = main_replay_buffer.rewards.at[jnp.arange(batch_size), target_batch_slot_indices].set(simulated_batch_buffer.rewards[:, 0])
        new_pol = main_replay_buffer.policies.at[jnp.arange(batch_size), target_batch_slot_indices].set(simulated_batch_buffer.policies[:, 0])
        new_val = main_replay_buffer.values.at[jnp.arange(batch_size), target_batch_slot_indices].set(simulated_batch_buffer.values[:, 0])
        new_last_move = main_replay_buffer.last_move_idx.at[jnp.arange(batch_size), target_batch_slot_indices].set(simulated_batch_buffer.last_move_idx[:, 0])

        # Update the index tracking the next slot to write to
        new_last_game_idx = main_replay_buffer.last_game_idx + 1

        main_replay_buffer = main_replay_buffer._replace(
            observations=new_obs,
            actions=new_act,
            rewards=new_rew,
            policies=new_pol,
            values=new_val,
            last_move_idx=new_last_move,
            last_game_idx=new_last_game_idx,
             # Reset current_game_step as it's not needed in the main buffer storage
            current_game_step=jnp.zeros_like(main_replay_buffer.current_game_step)
        )

        # Optional: Save buffer periodically
        if (i + 1) % 10 == 0 and buffer_save_path: # Save every 10 batches
             print(f"Saving replay buffer at batch {i+1}...")
             # Add saving logic here (e.g., using pickle or orbax checkpointing)
             # save_checkpoint(main_replay_buffer, buffer_save_path)


    print(f"--- Finished generating {n_game_batches_to_generate} game batches ---")
    # Optional: Final save
    if buffer_save_path:
        print(f"Saving final replay buffer...")
        # save_checkpoint(main_replay_buffer, buffer_save_path)

    # The main replay buffer is now filled (or partially filled / overwritten)
    # Return the final model states. The buffer exists in the scope calling this function.
    # If buffer needs to be returned explicitly, change signature.
    return states