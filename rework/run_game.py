# --- START OF FILE run_game.py ---

import jax
import jax.numpy as jnp
# No need for lax if using python loop
# from jax import lax
import chex
from functools import partial # Keep for potential internal uses if any
from typing import Callable, Tuple, Any, Dict
import numpy as np # Use numpy for storage array creation outside JIT

# Import necessary components from your existing files
from config import * # Includes IDT, FDT, UNVISITED, etc.
from nn_handler import NetworkOutputInitial, NetworkOutputRecurrent # Network output structures
# Ensure tree_handler is imported for TreeData and get_root_value_from_mcts
from tree_handler import TreeData # Make sure get_root_value_from_mcts exists/is correct
from ReplayBuffer import ReplayBuffer, GameData, add_game, BufferConfig # Use the non-jitted add_game
# Import MCTS components
from run_mcts import MCTSInput, MCTSConfig, run_mcts, NetworkApplyFn

from jax.experimental.checkify import JaxRuntimeError # Add 

# Define a type hint for environment state (can be complex, e.g., custom TTTState)
EnvState = Any
# Define type hints for env functions (adjust based on your env)
EnvResetFn = Callable[[chex.PRNGKey], Tuple[EnvState, chex.Array]] # key -> (state, obs)
EnvStepFn = Callable[[chex.PRNGKey, EnvState, IDT], Tuple[EnvState, chex.Array, FDT, jnp.bool_, dict]] # key, state, action -> (next_state, next_obs, reward, done, info)

@chex.dataclass(frozen=True)
class EpisodeRunnerConfig:
    """Static configuration for running an episode."""
    mcts_config: MCTSConfig
    max_steps_per_episode: int
    action_select_temperature: float # Temperature for sampling action from policy

# LoopState dataclass is not strictly needed with the Python loop approach

# --- Helper: Action Selection (Still JITted is fine) ---
@partial(jax.jit, static_argnames=('temperature', 'num_actions'))
def select_action(
    policy_probs: chex.Array,
    key: chex.PRNGKey,
    valid_mask: chex.Array, # IMPORTANT: For TTT, this mask MUST be accurate
    temperature: float,
    num_actions: int
) -> Tuple[IDT, chex.PRNGKey]:
    """Selects action based on policy probabilities and temperature."""
    next_key, sample_key = jax.random.split(key)

    def greedy_action(probs, mask):
        # Ensure valid actions have finite probability/score, invalid ones have -inf
        masked_probs = jnp.where(mask, probs, -jnp.inf)
        return jnp.argmax(masked_probs).astype(IDT)

    def sample_action(probs, mask, temp_key):
        # Filter probabilities based on the mask
        valid_probs = jnp.where(mask, probs, 0.0)
        # Ensure sum is positive for normalization, handle edge case where no valid moves (shouldn't happen mid-game)
        prob_sum = jnp.sum(valid_probs)
        safe_probs = jnp.where(prob_sum > 0, valid_probs / prob_sum, mask / jnp.sum(mask)) # Fallback: uniform over valid
        # Add tiny epsilon for numerical stability if needed, or rely on categorical handling
        # safe_probs = jnp.maximum(safe_probs, 1e-9)

        # Sample only from valid actions
        action = jax.random.categorical(temp_key, logits=jnp.log(safe_probs))
        return action.astype(IDT)

    action = jax.lax.cond( # Use lax.cond here as it's inside JIT
        temperature == 0.0,
        lambda: greedy_action(policy_probs, valid_mask),
        lambda: sample_action(policy_probs, valid_mask, sample_key)
    )
    return action, next_key

# --- Helper: Get Root Value (Still JITted is fine) ---
# Ensure this makes sense for your value representation (e.g., [-1, 1] for win/loss/draw)
@jax.jit
def get_root_value_from_mcts(tree: TreeData, policy_probs: chex.Array) -> FDT:
    """Estimates root value based on MCTS search results (Q-values and policy)."""
    root_q = tree.children_q_values[ROOT_INDEX]
    # Use the MCTS policy (derived from visits) to weight Q-values
    valid_mask = root_q > -jnp.inf # Q-values for valid actions should not be -inf after search
    value = jnp.sum(jnp.where(valid_mask, root_q * policy_probs, 0.0))
    # Consider clipping or scaling if value represents win probability etc.
    # value = jnp.tanh(value) # Example if internal values are unbounded
    return value.astype(FDT)

# --- run_episode_and_store (NO JIT DECORATOR) ---
def run_episode_and_store(
    initial_buffer: ReplayBuffer, # Pass the actual buffer instance
    initial_network_variables: chex.ArrayTree,
    initial_key: chex.PRNGKey,
    runner_config: EpisodeRunnerConfig,
    # --- Environment Interaction Functions ---
    env_reset_fn: EnvResetFn,
    env_step_fn: EnvStepFn,
    env_get_valid_mask_fn: Callable[[EnvState], chex.Array], # <<< NEW: Function to get valid moves
    # --- Network Functions ---
    network_apply_initial_fn: NetworkApplyFn, # Still needed for run_mcts
    network_apply_recurrent_fn: NetworkApplyFn, # Still needed for run_mcts
    # --- Configuration/Static Info ---
    buffer_config: BufferConfig, # Pass buffer_config directly
    mcts_static_config: Dict[str, int] # Dict containing static args for run_mcts
) -> Tuple[ReplayBuffer, chex.ArrayTree, chex.PRNGKey, FDT]: # Return updated buffer

    # Get dimensions directly from configs/constants
    T_storage = buffer_config.max_game_len
    T_runner = runner_config.max_steps_per_episode
    O = buffer_config.obs_dim
    A = buffer_config.num_actions # Should be 9 for TicTacToe
    H = mcts_static_config['hidden_size'] # Get from dict for MCTS
    N = mcts_static_config['max_nodes']   # Get from dict for MCTS

    assert A == 9, "Number of actions should be 9 for Tic Tac Toe"
    assert T_runner <= T_storage, f"Max episode steps ({T_runner}) cannot exceed buffer game length ({T_storage})"

    # --- Initialize State (using standard Python variables) ---
    key, reset_key = jax.random.split(initial_key)
    env_state, current_obs = env_reset_fn(reset_key)
    current_network_variables = initial_network_variables
    current_step = 0
    done = False
    total_reward_accumulated = 0.0

    # --- Use NumPy for temporary storage arrays ---
    game_obs_storage = np.zeros((T_storage, O), dtype=FDT)
    game_act_storage = np.full((T_storage,), UNVISITED, dtype=IDT)
    game_rew_storage = np.zeros((T_storage,), dtype=FDT)
    game_pol_storage = np.zeros((T_storage, A), dtype=FDT)
    game_val_storage = np.zeros((T_storage,), dtype=FDT)

    # --- Use standard Python while loop ---
    while not done and current_step < T_runner:
        t = current_step # Current step index
        loop_key, mcts_key, action_key, step_key = jax.random.split(key, 4)
        key = loop_key # Update key for next iteration

        # --- 1. Store current observation s_t ---
        game_obs_storage[t] = current_obs # Direct assignment to numpy array

        # --- 1b. Get Valid Action Mask --- <<< NEW for TicTacToe
        root_valid_mask = env_get_valid_mask_fn(env_state) # Get valid moves for current state

        # --- 2. Run MCTS (JITted) ---
        mcts_input = MCTSInput(
            initial_network_variables=current_network_variables,
            root_observation=current_obs,
            root_valid_mask=root_valid_mask, # Pass the correct mask
            mcts_config=runner_config.mcts_config
        )

        # Call the JITted run_mcts
        mcts_results = run_mcts(
            mcts_input=mcts_input,
            key=mcts_key,
            network_apply_initial_fn=network_apply_initial_fn,
            network_apply_recurrent_fn=network_apply_recurrent_fn,
            hidden_size=H,
            num_actions=A,
            max_nodes=N
        )

        policy_probs, final_tree, final_network_variables = mcts_results


        current_network_variables = final_network_variables # Update network state

        # --- 3. Store MCTS results (policy pi_t, value v_t) ---
        # Policy probs from MCTS should already respect the mask used internally
        game_pol_storage[t] = policy_probs
        root_value = get_root_value_from_mcts(final_tree, policy_probs) # JITted helper
        game_val_storage[t] = root_value

        # --- 4. Select action a_t ---
        action, action_key = select_action( # JITted helper
            policy_probs=policy_probs,
            key=action_key,
            valid_mask=root_valid_mask, # Use the valid mask for selection
            temperature=runner_config.action_select_temperature,
            num_actions=A
        )
        key = action_key # Update key
        game_act_storage[t] = action

        # --- 5. Step environment with action a_t ---
        next_env_state, next_obs, reward, done, _ = env_step_fn(
            step_key, env_state, action
        )
        reward = reward.astype(FDT) # Ensure correct type

        # --- 6. Store received reward r_{t+1} ---
        if t + 1 < T_storage:
            game_rew_storage[t + 1] = reward
        total_reward_accumulated += reward # Accumulate total reward (usually 0 until end for TTT)

        # --- 7. Update Loop State ---
        env_state = next_env_state
        current_obs = next_obs
        # 'done' is updated by env_step_fn
        current_step += 1
        # key and current_network_variables already updated

    # --- End of loop ---
    final_step_count = current_step # Actual number of steps executed

    # --- Convert storage to JAX arrays for GameData ---
    game_data_to_store = GameData(
        observations=jnp.asarray(game_obs_storage),
        actions=jnp.asarray(game_act_storage),
        rewards=jnp.asarray(game_rew_storage),
        root_policies=jnp.asarray(game_pol_storage),
        root_values=jnp.asarray(game_val_storage),
        game_length=jnp.array(final_step_count, dtype=IDT) # Actual valid length
    )

    # --- Add Game to Replay Buffer (outside loop, directly) ---
    final_buffer = initial_buffer
    if final_step_count > 0:
        # Call the non-jitted add_game function
        final_buffer = add_game(initial_buffer, game_data_to_store)

    # --- Return results ---
    return final_buffer, current_network_variables, key, jnp.array(total_reward_accumulated, dtype=FDT)

# --- END OF FILE run_game.py ---