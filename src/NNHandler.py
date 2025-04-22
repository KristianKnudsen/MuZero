import jax
import jax.numpy as jnp
from flax import nnx
from functools import partial
import optax
from typing import Dict, Tuple, TYPE_CHECKING
import jax.tree_util as jtu # Import JAX tree utilities

# Import SampledBatch type hint if defined elsewhere (e.g., ReplayBufferHandler)
if TYPE_CHECKING:
    from ReplayBufferHandler import SampledBatch

# --- Model Definitions (Unchanged) ---
class Prediction_nn(nnx.Module):
  def __init__(self, *, rngs: nnx.Rngs, hidden_size, action_dim):
    self.linear1 = nnx.Linear(hidden_size, 56, rngs=rngs)
    self.linear2 = nnx.Linear(56, 72, rngs=rngs)
    self.value = nnx.Linear(72, 1, rngs=rngs)
    self.policy = nnx.Linear(72, action_dim, rngs=rngs)

  def __call__(self, x):
    x = nnx.relu(self.linear1(x))
    x = nnx.relu(self.linear2(x))
    policy_logits = self.policy(x)
    value = self.value(x)
    return policy_logits, value

class Representation_nn(nnx.Module):
  def __init__(self, *, rngs: nnx.Rngs, input_dim, hidden_size):
    self.linear1 = nnx.Linear(input_dim, 56, rngs=rngs)
    self.linear2 = nnx.Linear(56, 72, rngs=rngs)
    self.s_0 = nnx.Linear(72, hidden_size, rngs=rngs)

  def __call__(self, x):
    x = nnx.relu(self.linear1(x))
    x = nnx.relu(self.linear2(x))
    s_0 = self.s_0(x)
    return s_0

class Dynamics_nn(nnx.Module):
  def __init__(self, *, rngs: nnx.Rngs, hidden_size, action_dim):
    # Input is concatenation of hidden state and one-hot action
    self.linear1 = nnx.Linear(hidden_size + action_dim, 560, rngs=rngs)
    self.linear2 = nnx.Linear(560, 260, rngs=rngs)
    self.hidden_head = nnx.Linear(260, hidden_size, rngs=rngs)
    self.reward_head = nnx.Linear(260, 1, rngs=rngs)

  def __call__(self, x):
    x = nnx.relu(self.linear1(x))
    x = nnx.relu(self.linear2(x))
    s_k = self.hidden_head(x)
    # Ensure reward head output matches expected shape (B,) if input is (B, ...)
    r_hat = self.reward_head(x).squeeze(-1)
    return s_k, r_hat

# --- NNX Inference Functions (Signatures Unchanged) ---

# No @nnx.jit here, JIT is usually applied to train_step or outer loops
def infer_root(
    r_graphdef: nnx.GraphDef, r_state: nnx.State,
    p_graphdef: nnx.GraphDef, p_state: nnx.State,
    batch: Dict[str, jax.Array]
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """
    Performs the initial representation and prediction steps.
    Returns: s_0, v_0, p_0
    """
    repr_model = nnx.merge(r_graphdef, r_state)
    pred_model = nnx.merge(p_graphdef, p_state)

    s_0 = repr_model(batch['obs'])
    p_logits, v_0 = pred_model(s_0)
    # Note: If stateful layers were used, need to capture updated states:
    # r_state = nnx.state(repr_model); p_state = nnx.state(pred_model)
    # For simple MLPs, state only changes via gradients.
    return s_0, v_0.squeeze(-1), p_logits # Squeeze value here

# No @nnx.jit here
def step_hidden_state(
    d_graphdef: nnx.GraphDef, d_state: nnx.State,
    p_graphdef: nnx.GraphDef, p_state: nnx.State,
    batch: Dict[str, jax.Array],
    action_dim: int
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Performs one step of dynamics and prediction.
    Returns: s_k, r_hat, p_k, v_k
    """
    dyn_model = nnx.merge(d_graphdef, d_state)
    pred_model = nnx.merge(p_graphdef, p_state)

    a = batch['a']
    a_onehot = jax.nn.one_hot(a, action_dim)
    x = jnp.concatenate([batch['s'], a_onehot], axis=-1)

    s_k, r_hat = dyn_model(x)
    p_k, v_k = pred_model(s_k)
    # Potentially capture updated state if needed:
    # d_state = nnx.state(dyn_model); p_state = nnx.state(pred_model)

    return s_k, r_hat, p_k, v_k.squeeze(-1) # Squeeze value here

# --- Loss and Training Functions (Updated) ---

# No @nnx.jit here
def muzero_unroll(
    r_graphdef: nnx.GraphDef, r_state: nnx.State,
    p_graphdef: nnx.GraphDef, p_state: nnx.State,
    d_graphdef: nnx.GraphDef, d_state: nnx.State,
    batch_obs: jax.Array,        # (B, obs_dim)
    batch_actions: jax.Array,    # (B, K)
    action_dim: int
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Performs the model unroll for the loss calculation.
       Returns predictions aligned with the K steps of actions.
       pred_values: (B, K) - Value prediction for state *before* action k
       pred_rewards: (B, K) - Reward prediction for taking action k
       pred_logits: (B, K, A) - Policy prediction for state *before* action k
    """
    repr_model = nnx.merge(r_graphdef, r_state)
    pred_model = nnx.merge(p_graphdef, p_state)
    dyn_model = nnx.merge(d_graphdef, d_state)

    s = repr_model(batch_obs)               # (B, hidden_size) Initial state s_0
    logits_list, value_list, reward_list = [], [], []

    num_unroll_steps = batch_actions.shape[1] # K

    # Predict for initial state s_0 (corresponds to step k=0)
    p_logits_curr, v_curr = pred_model(s)
    logits_list.append(p_logits_curr)
    value_list.append(v_curr.squeeze(-1)) # Value prediction V(s_0)

    # Loop over the K unroll steps (k=0 to K-1)
    for k in range(num_unroll_steps):
        a = batch_actions[:, k]             # Action a_k taken from state s_k
        a_onehot = jax.nn.one_hot(a, action_dim)
        s_input = jnp.concatenate([s, a_onehot], axis=-1) # Input to dynamics: (s_k, a_k)

        # Predict next state s_{k+1} and reward r_{k+1} (for taking action a_k)
        s_next, r_hat = dyn_model(s_input)
        reward_list.append(r_hat)          # Reward prediction R(s_k, a_k) -> corresponds to step k

        # Predict policy and value for the *next* state s_{k+1}
        if k < num_unroll_steps - 1: # Avoid prediction for state s_K if not needed
             p_logits_next, v_next = pred_model(s_next)
             logits_list.append(p_logits_next) # Policy prediction P(s_{k+1})
             value_list.append(v_next.squeeze(-1)) # Value prediction V(s_{k+1})

        s = s_next # Update state for the next iteration: s becomes s_{k+1}

    # Stack predictions
    # Values predicted for steps 0 to K-1 (total K predictions)
    pred_values = jnp.stack(value_list, axis=1)     # (B, K)
    # Rewards predicted for steps 0 to K-1 (total K predictions)
    pred_rewards = jnp.stack(reward_list, axis=1)   # (B, K)
    # Logits predicted for steps 0 to K-1 (total K predictions)
    pred_logits = jnp.stack(logits_list, axis=1)    # (B, K, A)

    return pred_values, pred_rewards, pred_logits


# No @nnx.jit here
def muzero_loss_fn(
    r_graphdef: nnx.GraphDef, r_state: nnx.State,
    p_graphdef: nnx.GraphDef, p_state: nnx.State,
    d_graphdef: nnx.GraphDef, d_state: nnx.State,
    batch: 'SampledBatch' # Use the imported type hint
) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array, jax.Array]]:

    obs = batch.obs                         # (B, obs_dim) Initial observation s_0
    actions = batch.actions                 # (B, K) Actions a_0 to a_{K-1}
    rewards_target = batch.rewards          # (B, K) True rewards r_1 to r_K
    policies_target = batch.policies        # (B, K, A) MCTS policy targets pi_0 to pi_{K-1}
    value_targets_true = batch.value_targets # (B, K) N-step value targets z_0 to z_{K-1}
    valid_mask = batch.valid_mask           # (B, K) Mask for valid steps

    action_dim = policies_target.shape[-1]

    # Get model predictions by unrolling (predictions for steps 0..K-1)
    pred_values, pred_rewards, pred_logits = muzero_unroll(
        r_graphdef, r_state, p_graphdef, p_state, d_graphdef, d_state,
        obs, actions, action_dim
    ) # Shapes: (B, K), (B, K), (B, K, A)

    # --- Calculate Losses ---
    # Ensure masks are broadcastable if needed, but direct multiplication works here.
    mask_sum = jnp.sum(valid_mask) + 1e-8 # Add epsilon for stability

    # Value loss: Compare predicted V(s_k) with target z_k
    value_loss = jnp.sum(((pred_values - value_targets_true) ** 2) * valid_mask) / mask_sum

    # Reward loss: Compare predicted R(s_k, a_k) with target r_{k+1}
    reward_loss = jnp.sum(((pred_rewards - rewards_target) ** 2) * valid_mask) / mask_sum

    # Policy loss: Compare predicted P(s_k) with target pi_k
    # Reshape mask for broadcasting with cross-entropy loss isn't needed
    # if we compute loss per element then mask and average.
    policy_loss_per_step = optax.softmax_cross_entropy(
        logits=pred_logits,     # (B, K, A)
        labels=policies_target  # (B, K, A)
    ) # shape (B, K)
    policy_loss = jnp.sum(policy_loss_per_step * valid_mask) / mask_sum

    # Apply scaling factors (hyperparameters, tune as needed)
    # These values seemed arbitrary before, adjust based on observed loss magnitudes
    reward_loss_scaled = reward_loss # * 1.0 (or other factor)
    value_loss_scaled = value_loss   # * 1.0 (or other factor)
    policy_loss_scaled = policy_loss # * 1.0 (or other factor)

    # Combine losses
    total_loss = value_loss_scaled + reward_loss_scaled + policy_loss_scaled
    aux_losses = (value_loss, reward_loss, policy_loss) # Return unscaled losses for logging

    # TODO: Add weight decay loss if desired

    # Note: If models had stateful layers (BatchNorm), muzero_unroll
    # would need to return updated states to be handled by train_step.
    return total_loss, aux_losses

# Define TrainState (remains the same conceptually)
class TrainState(nnx.Object):
    def __init__(self, r_state: nnx.State, p_state: nnx.State, d_state: nnx.State,
                 opt_state_r: optax.OptState, opt_state_p: optax.OptState, opt_state_d: optax.OptState):
        self.r_state = r_state
        self.p_state = p_state
        self.d_state = d_state
        self.opt_state_r = opt_state_r
        self.opt_state_p = opt_state_p
        self.opt_state_d = opt_state_d

def train_step(
    # --- Static args ---
    r_graphdef: nnx.GraphDef, p_graphdef: nnx.GraphDef, d_graphdef: nnx.GraphDef,
    optimizer_r: optax.GradientTransformation,
    optimizer_p: optax.GradientTransformation,
    optimizer_d: optax.GradientTransformation,
    # --- Dynamic args (individual states) ---
    r_state: nnx.State,       # Pass individual states
    p_state: nnx.State,
    d_state: nnx.State,
    opt_state_r: optax.OptState,
    opt_state_p: optax.OptState,
    opt_state_d: optax.OptState,
    batch: 'SampledBatch' # Expects SampledBatch from ReplayBufferHandler
) -> Tuple[ # Return individual updated states
           nnx.State, nnx.State, nnx.State,
           optax.OptState, optax.OptState, optax.OptState,
           jax.Array, Tuple[jax.Array, jax.Array, jax.Array]
          ]:
    """
    Performs a single training step using the standard NNX update pattern.
    Accepts and returns individual state components.
    """
    # --- Loss and Gradients ---
    # Define loss function that takes current states as input
    def compute_loss(current_r_state, current_p_state, current_d_state):
        loss, aux = muzero_loss_fn(
            r_graphdef, current_r_state,
            p_graphdef, current_p_state,
            d_graphdef, current_d_state,
            batch
        )
        # TODO: Add weight decay here if desired
        return loss, aux

    # Compute gradients with respect to model states (passed as args 0, 1, 2)
    grad_fn = nnx.value_and_grad(compute_loss, argnums=(0, 1, 2), has_aux=True)
    # Get loss, auxiliary losses, and gradients for each model's state
    (loss, aux_losses), (grads_r, grads_p, grads_d) = grad_fn(
        r_state, p_state, d_state # Use the states passed directly to train_step
    )

    # --- Apply Optimizer Updates using nnx.merge ---

    # Representation Model
    params_r = r_state.filter(nnx.Param) # Filter Params from current r_state
    grads_params_r = grads_r.filter(nnx.Param) # Filter Param gradients from grads_r
    # Calculate updates and new optimizer state for R model
    updates_r, new_opt_state_r = optimizer_r.update(grads_params_r, opt_state_r, params_r)
    # Apply updates to the R model parameters
    new_params_r = optax.apply_updates(params_r, updates_r)
    # Merge the updated parameters back into a new R model state, using the graphdef
    new_r_state = nnx.merge(r_graphdef, r_state, new_params_r)

    # Prediction Model
    params_p = p_state.filter(nnx.Param) # Filter Params from current p_state
    grads_params_p = grads_p.filter(nnx.Param) # Filter Param gradients from grads_p
    # Calculate updates and new optimizer state for P model
    updates_p, new_opt_state_p = optimizer_p.update(grads_params_p, opt_state_p, params_p)
    # Apply updates to the P model parameters
    new_params_p = optax.apply_updates(params_p, updates_p)
    # Merge the updated parameters back into a new P model state, using the graphdef
    new_p_state = nnx.merge(p_graphdef, p_state, new_params_p)

    # Dynamics Model
    params_d = d_state.filter(nnx.Param) # Filter Params from current d_state
    grads_params_d = grads_d.filter(nnx.Param) # Filter Param gradients from grads_d
    # Calculate updates and new optimizer state for D model
    updates_d, new_opt_state_d = optimizer_d.update(grads_params_d, opt_state_d, params_d)
    # Apply updates to the D model parameters
    new_params_d = optax.apply_updates(params_d, updates_d)
    # Merge the updated parameters back into a new D model state, using the graphdef
    new_d_state = nnx.merge(d_graphdef, d_state, new_params_d)

    # Return the updated components individually
    return (new_r_state, new_p_state, new_d_state,
            new_opt_state_r, new_opt_state_p, new_opt_state_d,
            loss, aux_losses)