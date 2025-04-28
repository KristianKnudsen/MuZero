import jax
import jax.numpy as jnp
import chex
import optax # Needed later for train_step, good to import here
from functools import partial

import jax.debug # Import debug module

# Import necessary components from other files
from config import FDT, IDT
from nn_handler import MuZeroNetwork, NetworkOutputInitial, NetworkOutputRecurrent
from ReplayBuffer import TrainingBatch # We need the batch structure

def log_unroll_step_data_cb(k, norm, pred_r, target_r, mask):
    # This function receives concrete values (likely NumPy arrays or scalars)
    print(f"CALLBACK => k={k} StateNorm={norm:.4f} PredR={pred_r:.4f} TargetR={target_r} Mask={mask}")
    # No explicit return needed for callback used only for side effects

#@partial(jax.jit, static_argnames=("network",)) # JIT the loss computation, static network
def compute_loss(
    params: chex.ArrayTree,
    # Add variables_non_params if network uses batch stats etc.
    # variables_non_params: chex.ArrayTree,
    batch: TrainingBatch,
    network: MuZeroNetwork,
    key: chex.PRNGKey # May be needed if loss involves sampling/dropout
) -> tuple[chex.Scalar, dict]: # Return total loss and a dict of individual losses
    """
    Computes the MuZero loss for a batch of trajectory segments.

    Args:
        params: The network parameters ('params' collection).
        batch: A TrainingBatch containing observations, actions, and targets.
        network: The MuZeroNetwork instance.
        key: PRNG key for potential stochastic operations within the loss.

    Returns:
        A tuple containing:
            - total_loss: The scalar combined loss.
            - loss_info: A dictionary containing individual loss components
                         (e.g., 'policy_loss', 'value_loss', 'reward_loss').
    """
    batch_size, K_plus_1, obs_dim = batch.observations_traj.shape
    K = batch.actions_traj.shape[1] # Unroll steps
    num_actions = batch.target_policies_traj.shape[-1]

    # Combine params with non-params if needed for network.apply
    # Example: variables = {'params': params, 'batch_stats': variables_non_params}
    variables = {'params': params} # Assuming only params for now

    # --- 1. Initial Inference ---
    # Get s0 from the batch
    initial_obs = batch.observations_traj[:, 0] # Shape: (batch_size, obs_dim)

    # Prepare RNGs if network uses dropout etc. during inference
    # key, init_inference_key = jax.random.split(key)
    # rngs_dict = {'dropout': init_inference_key} # Example
    rngs_dict = None # Assuming no RNGs needed for inference in this simple case

    # Apply initial inference
    # Note: network_apply_initial_fn returns (output, updated_variables)
    # We assume variables don't change during inference here for simplicity
    network_output_init = network.apply(
        variables,
        initial_obs,
        method=network.initial_inference,
        rngs=rngs_dict
        # Mutable=False # No mutable state needed for inference
    )
    # network_output_init contains: hidden_state (s0), policy_logits (p0), value (v0)

    # --- 2. Recurrent Inference Unroll ---
    # We need to collect hidden states [s0, s1, ..., sK]
    # and predictions [ (p0, v0), (r1, p1, v1), ..., (rK, pK, vK) ]

    # Initialize storage for predictions over the unroll steps
    # We need K+1 values (v_0 to v_K) and policy logits (p_0 to p_K)
    # We need K rewards (r_1 to r_K)
    predicted_values = jnp.zeros((batch_size, K + 1), dtype=FDT)
    predicted_policies = jnp.zeros((batch_size, K + 1, num_actions), dtype=FDT)
    predicted_rewards = jnp.zeros((batch_size, K), dtype=FDT) # Only K rewards predicted

    # Store initial predictions (v0, p0)
    predicted_values = predicted_values.at[:, 0].set(network_output_init.value)
    predicted_policies = predicted_policies.at[:, 0, :].set(network_output_init.policy_logits)

    # Define the scan function body
    def unroll_step(prev_hidden_state, step_input_with_index):
        k, action = step_input_with_index
        rngs_dict_k = None

        network_output_rec = network.apply(
            variables, prev_hidden_state, action,
            method=network.recurrent_inference, rngs=rngs_dict_k
        )
        next_hidden_state = network_output_rec.hidden_state
        pred_reward = network_output_rec.reward # pred_r_{k+1}

        # --- Logging via jax.debug.callback ---
        state_norm = jnp.linalg.norm(prev_hidden_state)
        # Focus on the first batch item for logging simplicity
        target_rew_k_0 = batch.target_rewards_traj[0, k] # Target r_{k+1} for batch 0
        mask_k_0 = batch.valid_mask[0, k] # Mask for state s_k for batch 0
        pred_reward_0 = pred_reward[0] # Predicted reward for batch 0

        # Register the callback
        # Arguments:
        # 1. Host function to call
        # 2. Arguments to pass to the host function (*args)
        jax.debug.callback(
            log_unroll_step_data_cb, # Function to run on host
            # Pass the values we want to log as distinct arguments:
            k,
            state_norm,
            pred_reward_0,
            target_rew_k_0,
            mask_k_0,
            ordered=True # Ensures callbacks execute in order (good for debugging loops)
        )
        # ------------------------------------

        outputs = (pred_reward, network_output_rec.policy_logits, network_output_rec.value)
        return next_hidden_state, outputs

    # Prepare inputs for the scan loop
    actions_K = batch.actions_traj # Shape: (batch_size, K)
    # Add indices 0..K-1 to the scan inputs
    scan_indices = jnp.arange(K)
    # Transpose actions and combine with indices
    scan_inputs = (scan_indices, actions_K.transpose((1, 0))) # Shape: (K,), (K, batch_size)

    # Run the scan
    initial_carry = network_output_init.hidden_state
    # Pass the modified unroll_step
    final_hidden_state, scan_outputs = jax.lax.scan(
        unroll_step, initial_carry, scan_inputs
    )

    # Unpack scan outputs (transpose back to batch-first)
    # scan_outputs = (rewards, policies, values) each shape (K, batch_size, ...)
    rewards_scan = scan_outputs[0].transpose((1, 0)) # Shape: (batch_size, K)
    policies_scan = scan_outputs[1].transpose((1, 0, 2)) # Shape: (batch_size, K, num_actions)
    values_scan = scan_outputs[2].transpose((1, 0)) # Shape: (batch_size, K)

    jax.debug.print("asd")

    # Store results in the prediction arrays
    predicted_rewards = predicted_rewards.at[:, :].set(rewards_scan) # r_1 to r_K
    predicted_policies = predicted_policies.at[:, 1:, :].set(policies_scan) # p_1 to p_K
    predicted_values = predicted_values.at[:, 1:].set(values_scan) # v_1 to v_K

    # Now we have:
    # predicted_policies: p0, p1, ..., pK
    # predicted_values:   v0, v1, ..., vK
    # predicted_rewards:  r1, r2, ..., rK

    # --- 3. Calculate Loss Components ---

    # Get targets from batch
    target_policies = batch.target_policies_traj # pi_0 to pi_{K-1} (Shape: B, K, A)
    target_values = batch.target_values_traj     # z_0 to z_{K-1} (Shape: B, K)
    target_rewards = batch.target_rewards_traj   # r_1 to r_K (Shape: B, K) - Immediate rewards

    # jax.debug.print('t_r {tr}', tr=target_rewards)

    valid_mask = batch.valid_mask                # Mask for steps 0 to K-1 (Shape: B, K)

    chex.assert_equal_shape([target_policies[:, :, 0], target_values, valid_mask])
    chex.assert_equal_shape([target_rewards, valid_mask])

    # --- Value Loss (v_k vs z_k for k = 0 to K-1) ---
    # Predictions v0 to v(K-1) needed
    value_preds_for_loss = predicted_values[:, :K]
    # MSE Loss: 0.5 * (z_k - v_k)^2
    value_loss_unmasked = 0.5 * jnp.square(target_values - value_preds_for_loss)
    # Apply mask (only consider valid steps)
    value_loss_masked = value_loss_unmasked * valid_mask
    # Average over valid steps and batch dimension
    total_valid_steps_value = jnp.sum(valid_mask)
    value_loss = jnp.sum(value_loss_masked) / jnp.maximum(total_valid_steps_value, 1.0)

    # --- Policy Loss (p_k vs pi_k for k = 0 to K-1) ---
    # Predictions p0 to p(K-1) needed
    policy_preds_for_loss = predicted_policies[:, :K, :]
    # Cross-Entropy Loss: -sum(pi_k * log_softmax(p_k))
    # Use optax's softmax_cross_entropy which expects logits
    policy_loss_unmasked = optax.softmax_cross_entropy(
        logits=policy_preds_for_loss, # Predicted logits (B, K, A)
        labels=target_policies        # Target probabilities (B, K, A)
    ) # Output shape: (B, K)
    # Apply mask
    policy_loss_masked = policy_loss_unmasked * valid_mask
    # Average over valid steps and batch dimension
    policy_loss = jnp.sum(policy_loss_masked) / jnp.maximum(total_valid_steps_value, 1.0)

    # --- Reward Loss (r_k vs target_r_k for k = 1 to K) ---
    # Predictions r1 to rK needed (already have this in predicted_rewards)
    reward_preds_for_loss = predicted_rewards # Shape: (B, K)
    # MSE Loss: 0.5 * (target_r_k - r_k)^2
    # Note: The mask 'valid_mask' corresponds to steps 0 to K-1.
    # The rewards r_k correspond to transitions ending at steps 1 to K.
    # So, reward r_k is valid if step k-1 was valid.
    reward_mask = valid_mask # Use the same mask, assuming r_k is relevant only if s_{k-1} was valid.
    reward_loss_unmasked = 0.5 * jnp.square(target_rewards - reward_preds_for_loss)
    # Apply mask
    reward_loss_masked = reward_loss_unmasked * reward_mask # Mask shape: (B, K)
    # Average over valid steps and batch dimension
    total_valid_steps_reward = jnp.sum(reward_mask)
    reward_loss = jnp.sum(reward_loss_masked) / jnp.maximum(total_valid_steps_reward, 1.0)


    # --- 4. Combine Losses (Add Weight Regularization if desired later) ---
    # Simple sum for now, can add weights (e.g., value_loss_weight)
    policy_loss_weight = 0.
    value_loss_weight = 0. # <<< Start with a lower weight
    reward_loss_weight = 1.0 # <<< Start with a lower weight (maybe even lower/zero for TTT)

    total_loss = policy_loss_weight * policy_loss + value_loss_weight * value_loss + reward_loss_weight * reward_loss

    loss_info = {
        'total_loss': total_loss,
        'policy_loss': policy_loss, # Log unweighted component
        'value_loss': value_loss,   # Log unweighted component
        'reward_loss': reward_loss # Log unweighted component
        # Optionally log weighted versions too
        #'policy_loss_weighted': policy_loss_weight * policy_loss,
        #'value_loss_weighted': value_loss_weight * value_loss,
        #'reward_loss_weighted': reward_loss_weight * reward_loss,
    }

    # Add regularization loss if applicable
    # e.g., l2_loss = 0.5 * sum(jnp.sum(jnp.square(p)) for p in jax.tree_leaves(params))
    # weight_decay = 1e-4
    # total_loss += weight_decay * l2_loss
    # loss_info['l2_loss'] = l2_loss

    return total_loss, loss_info

# --- Training Step ---

# Define train_step function signature (implementation later)
#@partial(jax.jit, static_argnames=("network", "optimizer"))
def train_step(
    params: chex.ArrayTree,
    opt_state: optax.OptState,
    # variables_non_params: chex.ArrayTree, # Add if network uses batch stats etc.
    batch: TrainingBatch,
    network: MuZeroNetwork,
    key: chex.PRNGKey,
    optimizer: optax.GradientTransformation
) -> tuple[chex.ArrayTree, optax.OptState, chex.Scalar, dict, chex.PRNGKey]:
    """Performs a single training step."""

    # Generate a subkey for the loss computation if needed
    key, loss_key = jax.random.split(key)

    # Define a function that computes loss given params and batch
    def loss_fn_for_grad(p):
        # Pass non-params if needed: compute_loss(p, variables_non_params, ...)
        loss_val, loss_info_dict = compute_loss(p, batch, network, loss_key)
        return loss_val, loss_info_dict # Return both loss and info dict

    # Calculate gradients and get loss/info simultaneously
    (loss_value, loss_info), grads = jax.value_and_grad(loss_fn_for_grad, has_aux=True)(params)

    # Apply optimizer updates
    updates, new_opt_state = optimizer.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Handle non-param updates if needed (e.g., update batch stats)
    # new_variables_non_params = ...

    # Return updated state and metrics
    # Add new_variables_non_params if needed
    return new_params, new_opt_state, loss_value, loss_info, key