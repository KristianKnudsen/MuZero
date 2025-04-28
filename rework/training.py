# --- START OF FILE training.py ---

import jax
import jax.numpy as jnp
import optax
import chex
from functools import partial
from typing import Tuple, Dict

# Import necessary components from other files
from config import *
from ReplayBuffer import TrainingBatch # Dataclass for the sampled batch
from nn_handler import MuZeroNetwork   # The network class

# --- Loss Calculation ---

@chex.dataclass(frozen=True)
class LossInfo:
    total_loss: FDT
    policy_loss: FDT
    value_loss: FDT
    reward_loss: FDT

      
@partial(jax.vmap, in_axes=(None, None, 0, 0, 0, 0, 0, 0, 0)) # Vmap over the batch dimension
def calculate_single_loss(
    params: chex.ArrayTree,
    network: MuZeroNetwork, # Static network instance
    key: chex.PRNGKey,      # Per-example key
    # --- Batch elements (single trajectory segment) ---
    observations_traj: chex.Array, # (K+1, O) s_t .. s_{t+K}
    actions_traj: chex.Array,      # (K,)     a_{t+1} .. a_{t+K}
    target_policies_traj: chex.Array, # (K, A)   pi_t .. pi_{t+K-1}
    target_rewards_traj: chex.Array,  # (K,)     r_{t+1} .. r_{t+K}
    target_values_traj: chex.Array,   # (K,)     v_t .. v_{t+K-1}
    valid_mask: chex.Array        # (K,)     Mask for steps t..t+K-1
) -> LossInfo:
    """Calculates the MuZero loss for a single unrolled trajectory segment."""
    K = actions_traj.shape[0] # Number of unroll steps
    key, init_key, unroll_key = jax.random.split(key, 3)

    # --- 1. Initial Inference (State s_0) ---
    # Use observation s_t (index 0)
    initial_obs = observations_traj[0]
    rngs_init_dict = {'dropout': init_key} # Add other RNGs if needed
    # Note: network.apply needs 'params' wrapped in a dict if variables contained more than just 'params'
    network_output_init = network.apply(
        {'params': params}, # Pass params correctly
        initial_obs,
        method=network.initial_inference,
        rngs=rngs_init_dict
    )
    hidden_state_0 = network_output_init.hidden_state # s_0
    policy_logits_0 = network_output_init.policy_logits # p_0
    value_0 = network_output_init.value             # v_0

    # --- 2. Recurrent Unrolling (Steps k=1 to K) ---
    def unroll_step(carry_state, step_input):
        """Body function for lax.scan."""
        prev_hidden_state = carry_state
        action_k_plus_1, step_rng = step_input # Action a_{k+1}, key for this step

        rngs_rec_dict = {'dropout': step_rng} # Add other RNGs if needed
        network_output_rec = network.apply(
            {'params': params}, # Pass params correctly
            prev_hidden_state,
            action_k_plus_1,
            method=network.recurrent_inference,
            rngs=rngs_rec_dict
        )
        next_hidden_state = network_output_rec.hidden_state # s_{k+1}
        reward_pred = network_output_rec.reward             # r_pred_{k+1}
        policy_logits_pred = network_output_rec.policy_logits # p_pred_{k+1}
        value_pred = network_output_rec.value             # v_pred_{k+1}

        # Return next state as carry, predictions as output
        return next_hidden_state, (reward_pred, policy_logits_pred, value_pred)

    # Prepare inputs for scan: actions a_1..a_K and keys for each step
    unroll_keys = jax.random.split(unroll_key, K)
    scan_inputs = (actions_traj, unroll_keys) # Shape (K, A), (K, ...)

    # Run the scan
    final_state, (rewards_pred_traj, policy_logits_pred_traj, values_pred_traj) = jax.lax.scan(
        unroll_step, hidden_state_0, scan_inputs, length=K
    )
    # Output shapes: (K,), (K, A), (K,)
    # These are r_pred_1..K, p_pred_1..K, v_pred_1..K corresponding to states s_1..s_K

    # --- 3. Loss Calculation ---

    # Combine initial predictions (k=0) with recurrent predictions (k=1..K-1)
    # Policy: p_0, p_pred_1, ..., p_pred_{K-1}
    all_policy_logits_pred = jnp.concatenate(
        [jnp.expand_dims(policy_logits_0, 0), policy_logits_pred_traj[:-1]], axis=0
    )
    # Value: v_0, v_pred_1, ..., v_pred_{K-1}
    all_values_pred = jnp.concatenate(
        [jnp.expand_dims(value_0, 0), values_pred_traj[:-1]], axis=0
    )
    # Reward: r_pred_1, ..., r_pred_K (already have this shape)
    all_rewards_pred = rewards_pred_traj

    # --- Policy Loss (k=0 to K-1) ---
    # Compare predicted logits p_k with target policy pi_k
    # Target policies pi_t..pi_{t+K-1} are at target_policies_traj[0..K-1]
    policy_loss_per_step = optax.softmax_cross_entropy(
        logits=all_policy_logits_pred, # Shape (K, A)
        labels=target_policies_traj   # Shape (K, A)
    )
    # Mask and average over valid steps
    masked_policy_loss = jnp.where(valid_mask, policy_loss_per_step, 0.0)
    policy_loss = jnp.sum(masked_policy_loss) / jnp.maximum(jnp.sum(valid_mask), 1.0)

    # --- Value Loss (k=0 to K-1) ---
    # Compare predicted value v_k with target value v_k (from MCTS)
    # Target values v_t..v_{t+K-1} are at target_values_traj[0..K-1]
    value_loss_per_step = optax.l2_loss(
        predictions=all_values_pred,   # Shape (K,)
        targets=target_values_traj     # Shape (K,)
    ) # optax.l2_loss is 0.5 * (pred - target)^2
    masked_value_loss = jnp.where(valid_mask, value_loss_per_step, 0.0)
    value_loss = jnp.sum(masked_value_loss) / jnp.maximum(jnp.sum(valid_mask), 1.0)

    # --- Reward Loss (k=1 to K) ---
    # Compare predicted reward r_pred_k with target reward r_k
    # Target rewards r_{t+1}..r_{t+K} are at target_rewards_traj[0..K-1]
    reward_loss_per_step = optax.l2_loss(
        predictions=all_rewards_pred,     # Shape (K,) - r_pred_1..K
        targets=target_rewards_traj       # Shape (K,) - r_1..K
    )
    # Masking uses the same valid_mask[0..K-1], as reward r_k is valid if state s_{k-1} was valid
    masked_reward_loss = jnp.where(valid_mask, reward_loss_per_step, 0.0)
    reward_loss = jnp.sum(masked_reward_loss) / jnp.maximum(jnp.sum(valid_mask), 1.0)

    # --- Total Loss ---
    # Simple summation (can add weights later if needed)
    total_loss = policy_loss + value_loss + reward_loss

    return LossInfo(
        total_loss=total_loss,
        policy_loss=policy_loss,
        value_loss=value_loss,
        reward_loss=reward_loss
    )


def calculate_batch_loss(
    params: chex.ArrayTree,
    network: MuZeroNetwork, # Static network instance
    key: chex.PRNGKey,      # Single key for the batch
    batch: TrainingBatch
) -> Tuple[FDT, LossInfo]:
    """Calculates the average loss over the entire batch."""

    batch_size = batch.observations_traj.shape[0]
    keys = jax.random.split(key, batch_size)

    # Use the vmapped function
    batch_loss_info: LossInfo = calculate_single_loss(
        params,
        network,
        keys,
        batch.observations_traj,
        batch.actions_traj,
        batch.target_policies_traj,
        batch.target_rewards_traj,
        batch.target_values_traj,
        batch.valid_mask
    )

    # Average the losses over the batch dimension
    avg_loss_info = jax.tree_map(lambda x: jnp.mean(x, axis=0), batch_loss_info)

    return avg_loss_info.total_loss, avg_loss_info


# --- Training Step ---

@partial(jax.jit, static_argnames=("network", "optimizer"))
def train_step(
    params: chex.ArrayTree,        # Current network parameters ('params' part of variables)
    opt_state: optax.OptState,     # Current optimizer state
    batch: TrainingBatch,          # Sampled batch of data
    network: MuZeroNetwork,        # Static network instance
    key: chex.PRNGKey,             # PRNG Key for this step
    optimizer: optax.GradientTransformation # Static optimizer instance
) -> Tuple[chex.ArrayTree, optax.OptState, FDT, LossInfo, chex.PRNGKey]:
    """Performs a single training step (compute loss, grads, update params)."""
    step_key, next_key = jax.random.split(key)

    # Define the loss function to be differentiated
    loss_fn = partial(calculate_batch_loss, network=network, key=step_key, batch=batch)

    # Compute loss and gradients
    (loss_value, loss_info), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)

    # Compute updates based on gradients and optimizer state
    updates, new_opt_state = optimizer.update(grads, opt_state, params)

    # Apply updates to parameters
    new_params = optax.apply_updates(params, updates)

    return new_params, new_opt_state, loss_value, loss_info, next_key

# --- END OF FILE training.py ---