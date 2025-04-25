# --- START OF FILE test_training.py ---

import pytest # Changed import
import jax
import jax.numpy as jnp
import optax
import chex
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import components to be tested and their dependencies
from training import compute_loss, train_step
from nn_handler import init_network, MuZeroNetwork
from ReplayBuffer import TrainingBatch
from config import * # Import all configs
import tic_tac_toe_env as env # Need env dims

# --- Test Configuration ---
# Use small, consistent values for testing
TEST_BATCH_SIZE = 4
TEST_K_UNROLL_STEPS = 3 # K (Number of recurrent steps)
TEST_N_STEP = 5         # N (for target value calculation - needed for batch structure)
TEST_DISCOUNT = 0.99    # gamma
TEST_OBS_DIM = env.OBS_DIM
TEST_NUM_ACTIONS = env.NUM_ACTIONS

# Network Config (Small for TTT testing)
TEST_HIDDEN_SIZE = 16
TEST_ACTION_EMBED_SIZE = 4
TEST_REP_INTER_SIZE = 8
TEST_DYN_INTER_SIZE = 8
TEST_PRED_INTER_SIZE = 8

# --- Pytest Fixture for Shared Setup ---

@pytest.fixture(scope="module") # Use "module" scope for efficiency
def setup_data():
    """Pytest fixture to initialize network, optimizer, and dummy batch."""
    key = jax.random.PRNGKey(123)

    # --- Initialize Network ---
    key, net_key = jax.random.split(key)
    dummy_obs = jnp.zeros((TEST_OBS_DIM,), dtype=FDT)
    network, initial_variables = init_network(
        key=net_key,
        hidden_size=TEST_HIDDEN_SIZE,
        num_actions=TEST_NUM_ACTIONS,
        dummy_observation=dummy_obs,
        action_embedding_size=TEST_ACTION_EMBED_SIZE,
        rep_inter_size=TEST_REP_INTER_SIZE,
        dyn_inter_size=TEST_DYN_INTER_SIZE,
        pred_inter_size=TEST_PRED_INTER_SIZE
    )
    initial_params = initial_variables['params']
    # Assuming no other variables like batch_stats for simplicity here

    # --- Initialize Optimizer ---
    optimizer = optax.adam(learning_rate=1e-3)
    initial_opt_state = optimizer.init(initial_params)

    # --- Create Dummy Batch ---
    key, batch_key = jax.random.split(key)
    dummy_batch = _create_dummy_batch(batch_key)

    # Return all necessary components
    return {
        "key": key,
        "network": network,
        "initial_params": initial_params,
        "optimizer": optimizer,
        "initial_opt_state": initial_opt_state,
        "dummy_batch": dummy_batch
    }

# Helper function (can be outside the fixture)
def _create_dummy_batch(key: chex.PRNGKey) -> TrainingBatch:
    """Creates a TrainingBatch with plausible random data."""
    B = TEST_BATCH_SIZE
    K = TEST_K_UNROLL_STEPS
    O = TEST_OBS_DIM
    A = TEST_NUM_ACTIONS

    key, obs_key, act_key, pol_key, val_key, rew_key, mask_key = jax.random.split(key, 7)

    # Observations: s_t, ..., s_{t+K} -> shape (B, K+1, O)
    obs_traj = jax.random.normal(obs_key, (B, K + 1, O), dtype=FDT)

    # Actions: a_{t+1}, ..., a_{t+K} -> shape (B, K)
    actions_traj = jax.random.randint(act_key, (B, K), minval=0, maxval=A, dtype=IDT)

    # Target Policies: pi_t, ..., pi_{t+K-1} -> shape (B, K, A)
    target_policy_logits = jax.random.normal(pol_key, (B, K, A), dtype=FDT)
    target_policies_traj = jax.nn.softmax(target_policy_logits, axis=-1)

    # Target Values: z_t, ..., z_{t+K-1} -> shape (B, K)
    target_values_traj = jax.random.normal(val_key, (B, K), dtype=FDT)

    # Target Rewards: r_{t+1}, ..., r_{t+K} -> shape (B, K)
    target_rewards_traj = jax.random.choice(rew_key, jnp.array([0.0, 1.0, -1.0], dtype=FDT), (B, K))

    # Valid Mask: Steps 0 to K-1 -> shape (B, K)
    valid_mask_base = jnp.ones((B, K), dtype=jnp.bool_)
    mask_out_last = jax.random.choice(mask_key, jnp.array([True, False]), (B,), p=jnp.array([0.9, 0.1]))
    valid_mask = valid_mask_base.at[:, -1].set(mask_out_last & valid_mask_base[:, -1])
    if K > 0:
         valid_mask = valid_mask.at[0,0].set(True) # Ensure at least one valid step

    return TrainingBatch(
        observations_traj=obs_traj,
        actions_traj=actions_traj,
        target_policies_traj=target_policies_traj,
        target_rewards_traj=target_rewards_traj,
        target_values_traj=target_values_traj,
        valid_mask=valid_mask
    )

# --- Test Functions ---

def test_compute_loss_smoke_test(setup_data):
    """Test if compute_loss runs and returns expected types/structure."""
    key, loss_key = jax.random.split(setup_data["key"]) # Use key from fixture
    setup_data["key"] = key # Update key state if needed later

    total_loss, loss_info = compute_loss(
        params=setup_data["initial_params"],
        batch=setup_data["dummy_batch"],
        network=setup_data["network"],
        key=loss_key
    )

    # Check types and shapes with standard assert
    assert isinstance(total_loss, jnp.ndarray)
    assert total_loss.shape == ()
    assert total_loss.dtype == FDT

    assert isinstance(loss_info, dict)
    expected_keys = ['total_loss', 'policy_loss', 'value_loss', 'reward_loss']
    assert sorted(loss_info.keys()) == sorted(expected_keys) # Check keys

    for key, value in loss_info.items():
        assert isinstance(value, jnp.ndarray), f"Loss component '{key}' has wrong type"
        assert value.shape == (), f"Loss component '{key}' is not scalar"
        assert value.dtype == FDT, f"Loss component '{key}' has wrong dtype"
        # Check for NaN/Inf
        assert not jnp.isnan(value).item(), f"Loss component '{key}' is NaN"
        assert not jnp.isinf(value).item(), f"Loss component '{key}' is Inf"

def test_train_step_smoke_test(setup_data):
    """Test if train_step runs and returns expected types/structure."""
    key, step_key = jax.random.split(setup_data["key"])
    setup_data["key"] = key

    new_params, new_opt_state, loss_value, loss_info, _ = train_step(
        params=setup_data["initial_params"],
        opt_state=setup_data["initial_opt_state"],
        batch=setup_data["dummy_batch"],
        network=setup_data["network"],
        key=step_key,
        optimizer=setup_data["optimizer"]
    )

    # Check types and shapes using Chex for trees
    chex.assert_trees_all_equal_shapes_and_dtypes(new_params, setup_data["initial_params"])
    assert isinstance(new_opt_state, type(setup_data["initial_opt_state"]))

    assert isinstance(loss_value, jnp.ndarray)
    assert loss_value.shape == ()
    assert loss_value.dtype == FDT
    assert not jnp.isnan(loss_value).item(), "Train step loss is NaN"
    assert not jnp.isinf(loss_value).item(), "Train step loss is Inf"

    assert isinstance(loss_info, dict)
    expected_keys = ['total_loss', 'policy_loss', 'value_loss', 'reward_loss']
    assert sorted(loss_info.keys()) == sorted(expected_keys)

def test_train_step_updates_params(setup_data):
    """Test if train_step actually changes parameters (grads are non-zero)."""
    key, step_key = jax.random.split(setup_data["key"])
    setup_data["key"] = key

    initial_params = setup_data["initial_params"]

    new_params, _, loss_value, _, _ = train_step(
        params=initial_params,
        opt_state=setup_data["initial_opt_state"],
        batch=setup_data["dummy_batch"],
        network=setup_data["network"],
        key=step_key,
        optimizer=setup_data["optimizer"]
    )

    # Use chex.assert_trees_all_close to check if params are different.
    # We expect them *not* to be close if gradients were non-zero.
    try:
        chex.assert_trees_all_close(initial_params, new_params, atol=1e-6, rtol=1e-6)
        # If the above line does NOT raise an error, it means the params are the same.
        params_are_same = True
    except AssertionError:
        # If it raises an error, the params are different (which is expected).
        params_are_same = False

    assert not params_are_same, "Parameters did not change after train_step, gradients might be zero."

# No need for if __name__ == '__main__' block with pytest

# --- END OF FILE test_training.py ---