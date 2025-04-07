import jax
import jax.numpy as jnp
from flax import nnx
from functools import partial
import optax
from typing import Dict, Tuple
import jax.tree_util as jtu # Import JAX tree utilities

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

# --- NNX Inference Functions (Modified Signatures) ---

def infer_root(
    r_graphdef: nnx.GraphDef, r_state: nnx.State,
    p_graphdef: nnx.GraphDef, p_state: nnx.State,
    batch: Dict[str, jax.Array]
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """
    Performs the initial representation and prediction steps.

    Args:
        r_graphdef, r_state: GraphDef and State for the representation model.
        p_graphdef, p_state: GraphDef and State for the prediction model.
        batch: Dictionary containing 'obs'.

    Returns:
        s_0: root hidden state
        v_0: root value
        p_0: Policy logits at root
    """
    repr_model = nnx.merge(r_graphdef, r_state)
    pred_model = nnx.merge(p_graphdef, p_state)

    s_0 = repr_model(batch['obs'])
    p_logits, v_0 = pred_model(s_0)
    # Note: NNX models manage their state internally. If BatchNorm etc. were used,
    # you'd need to get the updated state: r_state = nnx.state(repr_model), p_state = nnx.state(pred_model)
    # For simple MLPs, state only changes via gradients during training.
    return s_0, v_0, p_logits

def step_hidden_state(
    d_graphdef: nnx.GraphDef, d_state: nnx.State,
    p_graphdef: nnx.GraphDef, p_state: nnx.State,
    batch: Dict[str, jax.Array],
    action_dim: int
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Performs one step of dynamics and prediction.

    Args:
        d_graphdef, d_state: GraphDef and State for the dynamics model.
        p_graphdef, p_state: GraphDef and State for the prediction model.
        batch: Dictionary containing 's' (hidden state) and 'a' (action).
        action_dim: Number of possible actions for one-hot encoding.

    Returns:
        s_k: next hidden state
        r_hat: predicted reward
        p_k: predicted policy logits
        v_k: predicted value
    """
    dyn_model = nnx.merge(d_graphdef, d_state)
    pred_model = nnx.merge(p_graphdef, p_state)

    a = batch['a']
    a_onehot = jax.nn.one_hot(a, action_dim)
    x = jnp.concatenate([batch['s'], a_onehot], axis=-1)

    s_k, r_hat = dyn_model(x)
    p_k, v_k = pred_model(s_k)
    # Again, potentially capture updated state if models had stateful layers:
    # d_state = nnx.state(dyn_model), p_state = nnx.state(pred_model)

    return s_k, r_hat, p_k, v_k

# --- Loss and Training Functions (Modified Signatures & Logic) ---

# Helper function for the loss calculation, accepts graphdefs and states
def muzero_unroll(
    r_graphdef: nnx.GraphDef, r_state: nnx.State,
    p_graphdef: nnx.GraphDef, p_state: nnx.State,
    d_graphdef: nnx.GraphDef, d_state: nnx.State,
    batch_obs: jax.Array,
    batch_actions: jax.Array,
    action_dim: int
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Performs the model unroll for the loss calculation."""
    repr_model = nnx.merge(r_graphdef, r_state)
    pred_model = nnx.merge(p_graphdef, p_state)
    dyn_model = nnx.merge(d_graphdef, d_state)

    s = repr_model(batch_obs)               # (B, hidden_size)
    logits_list, value_list, reward_list = [], [], []

    p_logits, v = pred_model(s)
    logits_list.append(p_logits)
    value_list.append(v.squeeze(-1))        # step 0 value prediction

    num_unroll_steps = batch_actions.shape[1]

    # Loop over the K unroll steps
    for k in range(num_unroll_steps):
        a = batch_actions[:, k]             # Action at step k
        a_onehot = jax.nn.one_hot(a, action_dim)
        s_input = jnp.concatenate([s, a_onehot], axis=-1)

        # Predict next state and reward with dynamics model
        s_next, r = dyn_model(s_input)
        # Predict policy and value for the *next* state with prediction model
        p_logits_next, v_next = pred_model(s_next)

        # Store predictions
        reward_list.append(r)               # Reward prediction for taking action a in state s
        # Value prediction for the *next* state s_next (corresponds to step k+1)
        value_list.append(v_next.squeeze(-1))
        # Policy prediction for the *next* state s_next (corresponds to step k+1)
        logits_list.append(p_logits_next)

        s = s_next # Update state for the next iteration

    # Stack predictions along the time dimension (K)
    # Values predicted for steps 0 to K (total K+1 predictions)
    pred_values_all = jnp.stack(value_list, axis=1)     # (B, K+1)
    # Rewards predicted for steps 0 to K-1 (total K predictions)
    pred_rewards = jnp.stack(reward_list, axis=1)        # (B, K)
    # Logits predicted for steps 0 to K (total K+1 predictions)
    pred_logits_all = jnp.stack(logits_list, axis=1)    # (B, K+1, A)

    # Return predictions needed for loss (aligning with targets)
    # Policy/Value targets are for steps 0..K-1 -> Use logits/values from index 0..K-1
    pred_values = pred_values_all[:, :-1] # (B, K)
    pred_logits = pred_logits_all[:, :-1] # (B, K, A)
    # Reward targets are for steps 0..K-1 -> Use predicted rewards directly
    # pred_rewards already (B, K)

    return pred_values, pred_rewards, pred_logits

# Loss function remains conceptually similar but uses the unroll helper
def muzero_loss_fn(
    r_graphdef: nnx.GraphDef, r_state: nnx.State,
    p_graphdef: nnx.GraphDef, p_state: nnx.State,
    d_graphdef: nnx.GraphDef, d_state: nnx.State,
    batch # Expects SampledBatch structure from ReplayBufferHandler
) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array, jax.Array]]:

    obs = batch.obs                         # (B, obs_dim) Initial observation
    actions = batch.actions                 # (B, K) Actions taken from step 0 to K-1
    rewards_target = batch.rewards          # (B, K) True rewards received from step 0 to K-1
    policies_target = batch.policies        # (B, K, A) MCTS policy targets for step 0 to K-1
    value_target = batch.value_target       # (B, K) TD/MCTS value targets for step 0 to K-1
    valid_mask = batch.valid_mask           # (B, K) Mask for valid steps in the unroll

    action_dim = policies_target.shape[-1]

    # Get model predictions by unrolling
    pred_values, pred_rewards, pred_logits = muzero_unroll(
        r_graphdef, r_state, p_graphdef, p_state, d_graphdef, d_state,
        obs, actions, action_dim
    )

    # --- Calculate Losses ---
    # Ensure masks are broadcastable (B, K) -> (B, K) or (B, K, 1)
    mask_sum = jnp.sum(valid_mask) + 1e-8

    # Value loss
    value_loss = jnp.sum(((pred_values - value_target) ** 2) * valid_mask) / mask_sum
    # Reward loss
    reward_loss = jnp.sum(((pred_rewards - rewards_target) ** 2) * valid_mask) / mask_sum
    # Policy loss (softmax cross-entropy)
    # Reshape mask for broadcasting: (B, K) -> (B, K, 1) doesn't work directly with softmax_cross_entropy
    # Instead, compute loss per element and then mask and average
    policy_loss_per_step = optax.softmax_cross_entropy(
        logits=pred_logits,     # (B, K, A)
        labels=policies_target  # (B, K, A)
    ) # shape (B, K)
    policy_loss = jnp.sum(policy_loss_per_step * valid_mask) / mask_sum

  
    reward_loss = reward_loss * 10
    value_loss = value_loss * 10  

    # Combine losses (add optional scaling factors if needed)
    # Original code had 100x scaling, you might want to reintroduce or tune this
    total_loss = value_loss + reward_loss + policy_loss
    aux_losses = (value_loss, reward_loss, policy_loss)

    # Note: If models had stateful layers (BatchNorm), the muzero_unroll function
    # would need to return the updated states (r_state, p_state, d_state) as auxiliary
    # output here, to be handled by the train_step. For simple MLPs, this isn't needed.

    return total_loss, aux_losses

# Define a structure to hold all model states and optimizer states
class TrainState(nnx.Object):
    def __init__(self, r_state: nnx.State, p_state: nnx.State, d_state: nnx.State,
                 opt_state_r: optax.OptState, opt_state_p: optax.OptState, opt_state_d: optax.OptState):
        self.r_state = r_state
        self.p_state = p_state
        self.d_state = d_state
        self.opt_state_r = opt_state_r
        self.opt_state_p = opt_state_p
        self.opt_state_d = opt_state_d

@partial(jax.jit, static_argnames=("r_graphdef", "p_graphdef", "d_graphdef", "optimizer_r", "optimizer_p", "optimizer_d"))
def train_step(
    # Static args first
    r_graphdef: nnx.GraphDef, p_graphdef: nnx.GraphDef, d_graphdef: nnx.GraphDef,
    optimizer_r: optax.GradientTransformation,
    optimizer_p: optax.GradientTransformation,
    optimizer_d: optax.GradientTransformation,
    # Dynamic args (traceable pytrees)
    r_state: nnx.State,
    p_state: nnx.State,
    d_state: nnx.State,
    opt_state_r: optax.OptState,
    opt_state_p: optax.OptState,
    opt_state_d: optax.OptState,
    batch # Expects SampledBatch
) -> Tuple[nnx.State, nnx.State, nnx.State, # New model states
           optax.OptState, optax.OptState, optax.OptState, # New opt states
           jax.Array, Tuple[jax.Array, jax.Array, jax.Array]]: # Loss and aux
    """
    Performs a single training step using JAX Pytree utilities for state updates.
    """
    # --- Loss and Gradients ---
    def compute_loss(current_r_state, current_p_state, current_d_state):
        loss, aux = muzero_loss_fn(
            r_graphdef, current_r_state,
            p_graphdef, current_p_state,
            d_graphdef, current_d_state,
            batch
        )
        return loss, aux

    grad_fn = nnx.value_and_grad(compute_loss, argnums=(0, 1, 2), has_aux=True)
    (loss, aux_losses), (grads_r, grads_p, grads_d) = grad_fn(
        r_state, p_state, d_state
    )

    # --- Optimizer Updates Helper Function ---
    def _apply_updates(optimizer, grads, opt_state, params, original_state):
        grads_params = grads.filter(nnx.Param)
        updates, new_opt_state = optimizer.update(grads_params, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        # Flatten new params with paths into a dictionary for easy lookup
        new_params_flat, _ = jtu.tree_flatten_with_path(new_params)
        new_params_dict = {path: value for path, value in new_params_flat}

        # Define the update function for tree_map_with_path
        def _update_leaf(path, leaf):
            return new_params_dict.get(path, leaf) # Return updated value if path exists, else original leaf

        # Apply the update function to the original state tree
        new_state = jtu.tree_map_with_path(_update_leaf, original_state)
        return new_state, new_opt_state

    # --- Apply Updates to Each Model ---

    # Filter parameters once
    params_r = r_state.filter(nnx.Param)
    params_p = p_state.filter(nnx.Param)
    params_d = d_state.filter(nnx.Param)

    # Representation Model
    new_r_state, new_opt_state_r = _apply_updates(
        optimizer_r, grads_r, opt_state_r, params_r, r_state
    )

    # Prediction Model
    new_p_state, new_opt_state_p = _apply_updates(
        optimizer_p, grads_p, opt_state_p, params_p, p_state
    )

    # Dynamics Model
    new_d_state, new_opt_state_d = _apply_updates(
        optimizer_d, grads_d, opt_state_d, params_d, d_state
    )

    # Return the updated components individually
    return (new_r_state, new_p_state, new_d_state,
            new_opt_state_r, new_opt_state_p, new_opt_state_d,
            loss, aux_losses)