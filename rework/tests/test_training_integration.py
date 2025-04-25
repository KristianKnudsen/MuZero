# --- START OF FILE tests/test_training_integration.py ---

import pytest
import jax
import jax.numpy as jnp
import chex
import optax
from typing import Tuple
from functools import partial
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import necessary components
from config import *
from ReplayBuffer import (
    create_replay_buffer,
    add_game,
    sample,
    ReplayBuffer,
    GameData,
    TrainingBatch
)
from nn_handler import (
    MuZeroNetwork,
    init_network,
    NetworkOutputInitial,
    NetworkOutputRecurrent
)
from training import (
    compute_loss,
    train_step
)
# --- Test Configuration ---
TEST_BUFFER_SIZE_INTEGRATION = 10
TEST_MAX_GAME_LEN_INTEGRATION = 5
TEST_OBS_DIM_INTEGRATION = 3
TEST_NUM_ACTIONS_INTEGRATION = 4
TEST_HIDDEN_SIZE_INTEGRATION = 32
TEST_BATCH_SIZE_INTEGRATION = 2 # Ensure batch includes both game types
TEST_K_UNROLL_STEPS_INTEGRATION = 2 # Unroll steps for loss (t=0, 1)
TEST_N_STEP_RETURN_INTEGRATION = 1 # N-step return for value target (N=1 simplifies target)
TEST_LEARNING_RATE_INTEGRATION = 1e-3


# --- Fixtures ---
@pytest.fixture(scope="module")
def integration_buffer_config() -> BufferConfig:
    return BufferConfig(
        buffer_size=TEST_BUFFER_SIZE_INTEGRATION,
        max_game_len=TEST_MAX_GAME_LEN_INTEGRATION,
        obs_dim=TEST_OBS_DIM_INTEGRATION,
        num_actions=TEST_NUM_ACTIONS_INTEGRATION
    )

@pytest.fixture(scope="module")
def initial_key_integration() -> chex.PRNGKey:
    return jax.random.PRNGKey(123)

@pytest.fixture(scope="module")
def network_and_state(initial_key_integration: chex.PRNGKey) -> Tuple[MuZeroNetwork, chex.ArrayTree]:
    key, net_key = jax.random.split(initial_key_integration)
    dummy_obs = jnp.zeros((TEST_OBS_DIM_INTEGRATION,), dtype=FDT)
    network, initial_variables = init_network(
        key=net_key,
        hidden_size=TEST_HIDDEN_SIZE_INTEGRATION,
        num_actions=TEST_NUM_ACTIONS_INTEGRATION,
        dummy_observation=dummy_obs,
        action_embedding_size=8, rep_inter_size=16, dyn_inter_size=16, pred_inter_size=16,
    )
    return network, initial_variables

@pytest.fixture(scope="module")
def optimizer_instance() -> optax.GradientTransformation:
    return optax.adam(learning_rate=TEST_LEARNING_RATE_INTEGRATION)

# NEW Fixture for alternating games
@pytest.fixture
def populated_buffer_alternating(integration_buffer_config: BufferConfig) -> ReplayBuffer:
    """Creates a buffer and adds two games: P1 wins, then P-1 wins."""
    buffer = create_replay_buffer(integration_buffer_config)
    T = integration_buffer_config.max_game_len
    O = integration_buffer_config.obs_dim
    A = integration_buffer_config.num_actions

    # --- Game 1: P1 Wins ---
    game_len_1 = 3 # s0(P1), s1(P-1), s2(P1 wins) -> r3 = 1.0
    obs_1 = jnp.zeros((T, O), dtype=FDT)
    act_1 = jnp.full((T,), UNVISITED, dtype=IDT)
    rew_1 = jnp.zeros((T,), dtype=FDT)
    pol_1 = jnp.zeros((T, A), dtype=FDT)
    val_1 = jnp.zeros((T,), dtype=FDT)

    for i in range(game_len_1):
        obs_1 = obs_1.at[i].set(jnp.array([1, i, (1 if i%2==0 else -1)], dtype=FDT)) # Game ID 1
        act_1 = act_1.at[i].set(jnp.array(i % A, dtype=IDT))
        logits = jnp.array([-1.0 if j != (i%A) else 1.0 for j in range(A)])
        pol_1 = pol_1.at[i].set(jax.nn.softmax(logits))
    val_1 = val_1.at[0].set(1.0)
    val_1 = val_1.at[1].set(-1.0)
    val_1 = val_1.at[2].set(1.0)
    rew_1 = rew_1.at[game_len_1].set(1.0) # r3 = 1.0

    game_data_1 = GameData(
        observations=obs_1, actions=act_1, rewards=rew_1,
        root_policies=pol_1, root_values=val_1,
        game_length=jnp.array(game_len_1, dtype=IDT)
    )
    buffer = add_game(buffer, game_data_1)

    # --- Game 2: P-1 Wins ---
    # P1 moves at s0, P-1 moves at s1 and wins. P1 gets reward r2 = -1.0
    game_len_2 = 2
    obs_2 = jnp.zeros((T, O), dtype=FDT)
    act_2 = jnp.full((T,), UNVISITED, dtype=IDT)
    rew_2 = jnp.zeros((T,), dtype=FDT)
    pol_2 = jnp.zeros((T, A), dtype=FDT)
    val_2 = jnp.zeros((T,), dtype=FDT)

    for i in range(game_len_2):
        obs_2 = obs_2.at[i].set(jnp.array([-1, i, (1 if i%2==0 else -1)], dtype=FDT)) # Game ID -1
        act_2 = act_2.at[i].set(jnp.array((i+1) % A, dtype=IDT)) # Different actions
        logits = jnp.array([-1.0 if j != ((i+1)%A) else 1.0 for j in range(A)])
        pol_2 = pol_2.at[i].set(jax.nn.softmax(logits))
    val_2 = val_2.at[0].set(-1.0) # v0 (P1's turn, expects loss)
    val_2 = val_2.at[1].set(1.0)  # v1 (P-1's turn, expects win)
    # Reward for P1 is -1.0, occurs after P-1's move at s1, so stored at index 2
    rew_2 = rew_2.at[game_len_2].set(-1.0)

    game_data_2 = GameData(
        observations=obs_2, actions=act_2, rewards=rew_2,
        root_policies=pol_2, root_values=val_2,
        game_length=jnp.array(game_len_2, dtype=IDT)
    )
    buffer = add_game(buffer, game_data_2)

    assert buffer.current_size == 2
    return buffer


# Helper function to get predictions
def get_predictions(
    params: chex.ArrayTree,
    batch: TrainingBatch,
    network: MuZeroNetwork
) -> Tuple[chex.Array, chex.Array, chex.Array]:
    initial_obs = batch.observations_traj[:, 0]
    actions_k = batch.actions_traj
    variables = {'params': params}
    net_out_init: NetworkOutputInitial = network.apply(
        variables, initial_obs, method=network.initial_inference
    )
    pred_v_list = [net_out_init.value]
    pred_p_list = [net_out_init.policy_logits]
    pred_r_list = []
    current_hidden_state = net_out_init.hidden_state
    K = actions_k.shape[1]
    for k in range(K):
        action_k_plus_1 = actions_k[:, k]
        net_out_rec: NetworkOutputRecurrent = network.apply(
            variables, current_hidden_state, action_k_plus_1, method=network.recurrent_inference
        )
        pred_v_list.append(net_out_rec.value)
        pred_p_list.append(net_out_rec.policy_logits)
        pred_r_list.append(net_out_rec.reward)
        current_hidden_state = net_out_rec.hidden_state
    pred_values_for_loss = jnp.stack(pred_v_list[:-1], axis=1)
    pred_policies_for_loss = jnp.stack(pred_p_list[:-1], axis=1)
    pred_rewards_for_loss = jnp.stack(pred_r_list, axis=1)
    return pred_values_for_loss, pred_policies_for_loss, pred_rewards_for_loss

# --- The Test Function (Modified with Debugging and Explicit Fail) ---

def test_train_step_improves_predictions_alternating(
    populated_buffer_alternating: ReplayBuffer, # Use the new buffer
    network_and_state: Tuple[MuZeroNetwork, chex.ArrayTree],
    optimizer_instance: optax.GradientTransformation,
    initial_key_integration: chex.PRNGKey
):
    """Tests if train_step moves predictions closer to targets for alternating wins."""
    buffer = populated_buffer_alternating
    network, initial_variables = network_and_state
    optimizer = optimizer_instance
    key = initial_key_integration

    assert buffer.current_size == 2 # Ensure both games are present
    opt_state = optimizer.init(initial_variables['params'])
    current_params = initial_variables['params']

    key, sample_key, train_key = jax.random.split(key, 3)
    # Sample batch size 2, likely getting one of each game type
    batch, sample_key_out = sample( # Capture the output key if needed later
        buffer=buffer,
        key=sample_key,
        batch_size=TEST_BATCH_SIZE_INTEGRATION, # B=2
        unroll_steps=TEST_K_UNROLL_STEPS_INTEGRATION, # K=2 -> z0, z1 / r1, r2
        n_step=TEST_N_STEP_RETURN_INTEGRATION,       # N=1
        discount=1.0
    )
    batch.target_values_traj.block_until_ready() # Ensure sampling is done

    # === DEBUG PRINTS for Sampled Batch ===
    print("\n--- Sampled Batch Debug ---")
    print(f"Batch Shape - Observations: {batch.observations_traj.shape}") # Should be (B, K+1, O)
    print(f"Batch Shape - Target Values: {batch.target_values_traj.shape}") # Should be (B, K)
    print(f"Batch Shape - Target Rewards: {batch.target_rewards_traj.shape}") # Should be (B, K)
    print(f"Batch Shape - Valid Mask: {batch.valid_mask.shape}") # Should be (B, K)

    print("Sampled Target Values (z_k):")
    print(batch.target_values_traj)
    print("Sampled Target Rewards (r_{k+1}):")
    print(batch.target_rewards_traj)
    print("Sampled Valid Mask:")
    print(batch.valid_mask)
    print("Sampled Observations (First feature only - Game ID):") # Look at game ID if stored there
    print(batch.observations_traj[:, :, 0]) # Print first obs feature for each step

    # =====================================

    # --- Get Targets ---
    target_values = batch.target_values_traj
    target_policies = batch.target_policies_traj
    target_rewards = batch.target_rewards_traj
    valid_mask = batch.valid_mask

    # --- Get predictions BEFORE ---
    pred_val_before, pred_pol_before, pred_rew_before = get_predictions(
        current_params, batch, network
    )
    pred_val_before.block_until_ready() # Ensure computation finishes


    # --- Perform Training Step ---
    new_params, _, _, _, _ = train_step(
        params=current_params,
        opt_state=opt_state,
        batch=batch,
        network=network,
        key=train_key,
        optimizer=optimizer
    )

    # --- Get predictions AFTER ---
    pred_val_after, pred_pol_after, pred_rew_after = get_predictions(
        new_params, batch, network
    )
    pred_val_after.block_until_ready()


    # --- Assertions ---

    # 1. Overall Error Reduction (as before)
    val_error_before = jnp.sum(jnp.square(pred_val_before - target_values) * valid_mask) / jnp.sum(valid_mask)
    rew_error_before = jnp.sum(jnp.square(pred_rew_before - target_rewards) * valid_mask) / jnp.sum(valid_mask)
    pol_ce_before = jnp.sum(optax.softmax_cross_entropy(pred_pol_before, target_policies) * valid_mask) / jnp.sum(valid_mask)
    val_error_after = jnp.sum(jnp.square(pred_val_after - target_values) * valid_mask) / jnp.sum(valid_mask)
    rew_error_after = jnp.sum(jnp.square(pred_rew_after - target_rewards) * valid_mask) / jnp.sum(valid_mask)
    pol_ce_after = jnp.sum(optax.softmax_cross_entropy(pred_pol_after, target_policies) * valid_mask) / jnp.sum(valid_mask)

    val_error_before.block_until_ready(); val_error_after.block_until_ready()
    rew_error_before.block_until_ready(); rew_error_after.block_until_ready()
    pol_ce_before.block_until_ready(); pol_ce_after.block_until_ready()

    print(f"\n--- Overall Prediction Errors ---")
    print(f"Value Error | Before: {val_error_before.item():.6f} | After: {val_error_after.item():.6f}")
    print(f"Reward Error| Before: {rew_error_before.item():.6f} | After: {rew_error_after.item():.6f}")
    print(f"Policy CE   | Before: {pol_ce_before.item():.6f} | After: {pol_ce_after.item():.6f}")

    tolerance = 1e-5
    assert val_error_after < val_error_before + tolerance, "Overall Value prediction error did not decrease."
    assert pol_ce_after < pol_ce_before + tolerance, "Overall Policy prediction cross-entropy did not decrease."

    # 2. Directional Check for NEGATIVE Value Targets
    neg_target_mask = (target_values < 0.0) & valid_mask
    num_neg_targets = jnp.sum(neg_target_mask)
    num_neg_targets.block_until_ready() # Make sure calculation is done

    print(f"\nNumber of Negative Targets Detected: {num_neg_targets.item()}") # DEBUG

    if num_neg_targets > 0: # JAX bool can be used directly here
        # Average prediction error for negative targets
        neg_val_err_before = jnp.sum(jnp.square(pred_val_before - target_values) * neg_target_mask) / num_neg_targets
        neg_val_err_after = jnp.sum(jnp.square(pred_val_after - target_values) * neg_target_mask) / num_neg_targets

        # Average prediction *value* for negative targets
        avg_pred_for_neg_before = jnp.sum(pred_val_before * neg_target_mask) / num_neg_targets
        avg_pred_for_neg_after = jnp.sum(pred_val_after * neg_target_mask) / num_neg_targets

        neg_val_err_before.block_until_ready(); neg_val_err_after.block_until_ready()
        avg_pred_for_neg_before.block_until_ready(); avg_pred_for_neg_after.block_until_ready()

        print(f"\n--- Negative Value Target Check (Avg over {num_neg_targets.item()} steps) ---")
        print(f"Avg Target Value: {jnp.sum(target_values * neg_target_mask) / num_neg_targets:.4f}")
        print(f"Avg Pred Value | Before: {avg_pred_for_neg_before.item():.4f} | After: {avg_pred_for_neg_after.item():.4f}")
        print(f"Avg Error      | Before: {neg_val_err_before.item():.6f} | After: {neg_val_err_after.item():.6f}")

        # Assert that the average prediction moved DOWN (closer to negative targets)
        assert avg_pred_for_neg_after < avg_pred_for_neg_before + tolerance, \
            "Average prediction for negative targets did not decrease."
        # Assert that the error specifically for negative targets decreased
        assert neg_val_err_after < neg_val_err_before + tolerance, \
            "Error for negative value targets did not decrease."
    else:
        print("\n--- Negative Value Target Check ---")
        print("Skipped: No negative value targets found in this specific batch sample.")
        # FAIL the test explicitly if we expect negative targets
        pytest.fail("Expected negative value targets in the batch but found none.")


    print("\nTest successful: Training step improved predictions directionally.")


# --- END OF FILE tests/test_training_integration.py ---