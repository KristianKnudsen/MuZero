import jax
import jax.numpy as jnp
from jax import lax
import chex
from functools import partial
from typing import Callable, Tuple, Any

# Import necessary components from your existing files
from config import *
from nn_handler import MuZeroNetwork, NetworkOutputInitial, NetworkOutputRecurrent # Assuming these are defined
from tree_handler import TreeData # Assuming this is defined
from ReplayBuffer import ReplayBuffer, GameData, add_game # Use the corrected ReplayBuffer
from run_mcts import MCTSInput, MCTSConfig, run_mcts, NetworkApplyFn

# Define a type hint for environment state (can be complex)
EnvState = Any
# Define type hints for env functions (adjust based on your env)
EnvResetFn = Callable[[chex.PRNGKey], Tuple[EnvState, chex.Array]] # key -> (state, obs)
EnvStepFn = Callable[[chex.PRNGKey, EnvState, chex.Array], Tuple[EnvState, chex.Array, FDT, jnp.bool_, dict]] # key, state, action -> (next_state, next_obs, reward, done, info)

@chex.dataclass(frozen=True)
class EpisodeRunnerConfig:
    """Static configuration for running an episode."""
    mcts_config: MCTSConfig
    max_steps_per_episode: int
    num_actions: int
    obs_dim: int
    hidden_size: int
    max_nodes: int
    # Optional: Add temperature for action selection if needed
    # action_select_temperature: float = 1.0

@chex.dataclass(frozen=True)
class LoopState:
    """State carried within the lax.while_loop for an episode."""
    env_state: EnvState         # Current state of the environment simulator
    current_obs: chex.Array     # Observation corresponding to env_state
    network_variables: chex.ArrayTree # Current network parameters/state
    key: chex.PRNGKey           # Current PRNG key
    current_step: IDT           # Current step count within the episode
    done: jnp.bool_             # Flag indicating if the episode terminated

    # --- Temporary Storage for the current game trajectory ---
    game_obs_storage: chex.Array    # (max_steps, obs_dim)
    game_act_storage: chex.Array    # (max_steps,) - Action *taken* at step t
    game_rew_storage: chex.Array    # (max_steps,) - Reward received *for reaching* step t+1
    game_pol_storage: chex.Array    # (max_steps, num_actions) - MCTS policy at step t
    game_val_storage: chex.Array    # (max_steps,) - MCTS value at step t

@partial(jax.jit, static_argnames=(
    "env_reset_fn", "env_step_fn", "network_apply_initial_fn", "network_apply_recurrent_fn",
    "runner_config"
))
def run_episode_and_store(
    initial_buffer: ReplayBuffer,
    initial_network_variables: chex.ArrayTree,
    initial_key: chex.PRNGKey,
    runner_config: EpisodeRunnerConfig,
    env_reset_fn: EnvResetFn,
    env_step_fn: EnvStepFn,
    network_apply_initial_fn: NetworkApplyFn,
    network_apply_recurrent_fn: NetworkApplyFn,
) -> Tuple[ReplayBuffer, chex.ArrayTree, chex.PRNGKey, FDT]: # Returns buffer, net_vars, key, total_reward
    """
    Runs a single episode using MCTS, stores the trajectory in the replay buffer.
    """
    T = runner_config.max_steps_per_episode
    O = runner_config.obs_dim
    A = runner_config.num_actions

    # --- Initialize Loop State ---
    key, reset_key = jax.random.split(initial_key)
    env_state, current_obs = env_reset_fn(reset_key)

    initial_loop_state = LoopState(
        env_state=env_state,
        current_obs=current_obs,
        network_variables=initial_network_variables,
        key=key,
        current_step=jnp.array(0, dtype=IDT),
        done=jnp.array(False, dtype=jnp.bool_),
        # Initialize storage with padding
        game_obs_storage=jnp.zeros((T, O), dtype=FDT),
        game_act_storage=jnp.full((T,), UNVISITED, dtype=IDT),
        game_rew_storage=jnp.zeros((T,), dtype=FDT),
        game_pol_storage=jnp.zeros((T, A), dtype=FDT),
        game_val_storage=jnp.zeros((T,), dtype=FDT)
    )

    # --- Define Loop Condition and Body ---
    def loop_cond_fn(loop_state: LoopState) -> bool:
        """Continue while not done and steps < max_steps."""
        return (~loop_state.done) & (loop_state.current_step < T)

    def loop_body_fn(loop_state: LoopState) -> LoopState:
        """Performs one step of the episode."""
        t = loop_state.current_step
        key, mcts_key, action_key, step_key = jax.random.split(loop_state.key, 4)

        # --- 1. Run MCTS ---
        # Assume a function env.get_valid_mask(obs) exists or assume all actions valid
        # For simplicity, assume all actions potentially valid from MCTS perspective
        # (Real env mask might be applied during env.step)
        # If env provides mask: valid_actions_mask = env.get_valid_mask(loop_state.current_obs)
        # else:
        valid_actions_mask = jnp.ones((A,), dtype=jnp.bool_) # Placeholder

        mcts_input = MCTSInput(
            initial_network_variables=loop_state.network_variables,
            root_observation=loop_state.current_obs,
            root_valid_mask=valid_actions_mask,
            mcts_config=runner_config.mcts_config
        )
        policy_probs, final_tree, updated_network_variables = run_mcts(
            mcts_input=mcts_input,
            key=mcts_key,
            network_apply_initial_fn=network_apply_initial_fn,
            network_apply_recurrent_fn=network_apply_recurrent_fn,
            hidden_size=runner_config.hidden_size,
            num_actions=runner_config.num_actions,
            max_nodes=runner_config.max_nodes
        )

        # --- 2. Calculate MCTS Root Value (v_t) ---
        # Weighted average of Q-values based on the MCTS policy (visit counts)
        root_q_values = final_tree.children_q_values[ROOT_INDEX]
        # policy_probs is already normalized visit counts N(s,a)/N(s)
        # Handle potential -inf Q-values before multiplying
        safe_q_values = jnp.where(root_q_values > -jnp.inf, root_q_values, 0.0)
        mcts_value = jnp.sum(policy_probs * safe_q_values)

        # --- 3. Store Data (obs_t, pi_t, v_t) ---
        obs_storage = loop_state.game_obs_storage.at[t].set(loop_state.current_obs)
        pol_storage = loop_state.game_pol_storage.at[t].set(policy_probs)
        val_storage = loop_state.game_val_storage.at[t].set(mcts_value)

        # --- 4. Select Action ---
        # TODO: Implement temperature sampling if needed
        # action = jax.random.categorical(action_key, jnp.log(policy_probs + 1e-9) / temp) # Sampling
        action = jnp.argmax(policy_probs).astype(IDT) # Greedy

        # --- 5. Step Environment ---
        next_env_state, next_obs, reward, done, _ = env_step_fn(
            step_key, loop_state.env_state, action
        )

        # --- 6. Store Data (action_t, reward_{t+1}) ---
        # Store action taken at step t
        act_storage = loop_state.game_act_storage.at[t].set(action)
        # Store reward received for reaching step t+1 (store at index t for simplicity?)
        # Let's adjust: store reward received at step t+1 at index t+1?
        # MuZero paper: r_t is reward at step t.
        # Let's store reward received *after* taking action[t] at index t+1.
        # Requires storing one step beyond the loop end, handle after loop.
        # Alternative: Store reward received for reaching state t at index t.
        # Let's do that: rew[t] is reward for reaching obs[t]
        rew_storage = loop_state.game_rew_storage # Initialize outside loop
        # If t > 0, store reward for reaching current state t at index t
        # If t = 0, reward is 0 (or handle initial reward if env provides it)
        # This seems overly complex within loop.
        # Simplest: Store reward from env.step() at index t. Matches TrainingBatch rewards.
        rew_storage = loop_state.game_rew_storage.at[t].set(reward) # r_{t+1} in TrainingBatch is rew_storage[t]

        # --- 7. Update Loop State ---
        return loop_state.replace(
            env_state=next_env_state,
            current_obs=next_obs,
            network_variables=updated_network_variables, # Pass potentially updated vars
            key=key,
            current_step=t + 1,
            done=done,
            game_obs_storage=obs_storage,
            game_act_storage=act_storage,
            game_rew_storage=rew_storage,
            game_pol_storage=pol_storage,
            game_val_storage=val_storage
        )

    # --- Run the Episode Loop ---
    final_loop_state = lax.while_loop(loop_cond_fn, loop_body_fn, initial_loop_state)

    # --- Process Results After Loop ---
    final_step_count = final_loop_state.current_step # Number of steps executed (0 to N-1)

    # Extract valid trajectory parts
    valid_obs = final_loop_state.game_obs_storage[:final_step_count]
    valid_act = final_loop_state.game_act_storage[:final_step_count]
    # Rewards: Need rewards up to final_step_count-1 (rewards[t] used for z_{t-1})
    # Or, if rew_storage[t] = r_{t+1}, then we need up to final_step_count-1
    valid_rew = final_loop_state.game_rew_storage[:final_step_count]
    valid_pol = final_loop_state.game_pol_storage[:final_step_count]
    valid_val = final_loop_state.game_val_storage[:final_step_count]

    # Create GameData object
    # Ensure game_length is scalar array
    game_data = GameData(
        observations=valid_obs,
        actions=valid_act,
        rewards=valid_rew,
        root_policies=valid_pol,
        root_values=valid_val,
        game_length=final_step_count.astype(IDT) # Cast just in case
    )

    # --- Add Game to Replay Buffer ---
    # Use lax.cond to avoid adding empty games if max_steps_per_episode is 0
    # or if the game ended immediately at step 0.
    def add_valid_game(buffer_and_game):
        buf, game = buffer_and_game
        return add_game(buf, game)

    def return_buffer_unchanged(buffer_and_game):
        buf, game = buffer_and_game
        return buf

    updated_buffer = lax.cond(
        final_step_count > 0,
        add_valid_game,
        return_buffer_unchanged,
        (initial_buffer, game_data) # Pass tuple of operands
    )

    # Calculate total reward for logging (optional)
    total_reward = jnp.sum(valid_rew)

    return updated_buffer, final_loop_state.network_variables, final_loop_state.key, total_reward

# --- END Additions ---