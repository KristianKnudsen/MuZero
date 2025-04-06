import jax
import jax.numpy as jnp
from flax import nnx
from functools import partial
import optax

"""
Expected batch:
batch = {
    'image': Tensor of shape [batch_size, input_dim],
    'policy_target': Tensor of shape [batch_size] (int labels),
    'value_target': Tensor of shape [batch_size] (scalar values)
}
"""

class Prediction_nn(nnx.Module):
  def __init__(self, *, rngs: nnx.Rngs, hidden_size, action_dim):
    # Define a fully connected network with no convolutional layers
    # Assuming input is already flattened or will be flattened before passing
    self.linear1 = nnx.Linear(hidden_size, 56, rngs=rngs) 
    self.linear2 = nnx.Linear(56, 72, rngs=rngs)
    self.value = nnx.Linear(72, 1, rngs=rngs)
    self.policy = nnx.Linear(72, action_dim, rngs=rngs)
    
  # Forward pass
  def __call__(self, x):
    x = nnx.relu(self.linear1(x))
    x = nnx.relu(self.linear2(x))
    
    policy_logits = self.policy(x)  # shape: (batch_size, num_actions)
    value = self.value(x)           # shape: (batch_size, 1)
    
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
    # Define a fully connected network with no convolutional layers
    # Assuming input is already flattened or will be flattened before passing
    self.linear1 = nnx.Linear(hidden_size+action_dim, 560, rngs=rngs)  
    self.linear2 = nnx.Linear(560, 260, rngs=rngs)
    self.hidden_head = nnx.Linear(260, hidden_size, rngs=rngs)
    self.reward_head = nnx.Linear(260, 1, rngs=rngs)

  # Forward pass
  def __call__(self, x):
    x = nnx.relu(self.linear1(x))
    x = nnx.relu(self.linear2(x))
    
    s_k = self.hidden_head(x)
    r_hat = self.reward_head(x).squeeze(-1)
    
    return s_k, r_hat

@nnx.jit
def infer_root(h, f, batch):
    """ Parms:
        h: representation model
        f: prediction model
        batch: batch of observations

    returns:
        s_0: root hidden state
        v_0: root value
        p_0: Policy logits at root
    """
    s_0 = h(batch['obs'])
    p_logits, v_0 = f(s_0)
    return s_0, v_0, p_logits

@nnx.jit(static_argnames=("action_dim",))
def step_hidden_state(g, f, batch, action_dim):
    # batch['s'] has shape (B, hidden_size)
    # batch['a'] has shape (B,)
    a = batch['a']
    a_onehot = jax.nn.one_hot(a, action_dim)  # (B, action_dim)
    x = jnp.concatenate([batch['s'], a_onehot], axis=-1)  # (B, hidden_size + action_dim)

    # g(x) returns (s_k, r_hat)
    s_k, r_hat = g(x)  # s_k: (B, hidden_size), r_hat: (B,)

    # Now pass s_k (not the tuple) to your prediction model
    p_k, v_k = f(s_k)  # p_k: (B, action_dim), v_k: (B,1)

    return s_k, r_hat, p_k, v_k

@nnx.jit
def muzero_loss_fn(models, batch):
    repr_model = models["repr"]
    pred_model = models["pred"]
    dyn_model = models["dyn"]

    obs = batch.obs                         # (B, obs_dim)
    actions = batch.actions                 # (B, K)
    rewards = batch.rewards                 # (B, K)
    policies = batch.policies               # (B, K, A)
    value_target = batch.value_target       # (B, K)
    valid_mask = batch.valid_mask           # (B, K)

    s = repr_model(obs)                     # (B, hidden_size)
    logits_list, value_list, reward_list = [], [], []

    p_logits, v = pred_model(s)
    logits_list.append(p_logits)
    value_list.append(v.squeeze(-1))        # step 0

    for k in range(actions.shape[1]):
        a = actions[:, k]
        a_onehot = jax.nn.one_hot(a, logits_list[0].shape[-1])
        s_input = jnp.concatenate([s, a_onehot], axis=-1)
        s, r = dyn_model(s_input)
        p_logits, v = pred_model(s)

        reward_list.append(r)               # step k reward
        value_list.append(v.squeeze(-1))    # step k+1 value
        logits_list.append(p_logits)

    pred_values = jnp.stack(value_list[:-1], axis=1)     # (B, K) from t+1 to t+K
    pred_rewards = jnp.stack(reward_list, axis=1)        # (B, K)
    pred_logits = jnp.stack(logits_list[:-1], axis=1)    # (B, K, A)

    # Value loss over all steps using valid mask
    value_loss = 100.0 * jnp.sum(((pred_values - value_target) ** 2) * valid_mask) / (jnp.sum(valid_mask) + 1e-8)

    reward_loss = 100.0 * jnp.sum(((pred_rewards - rewards) ** 2) * valid_mask) / (jnp.sum(valid_mask) + 1e-8)

    policy_loss = optax.softmax_cross_entropy(
        logits=pred_logits,
        labels=policies
    )
    policy_loss = jnp.sum(policy_loss * valid_mask) / (jnp.sum(valid_mask) + 1e-8)

    total_loss = value_loss + reward_loss + policy_loss
    return total_loss, (value_loss, reward_loss, policy_loss)

@nnx.jit
def train_step(models: dict[str, nnx.Module], optimizers: dict[str, nnx.Optimizer], batch):
    def loss_fn(models):
        return muzero_loss_fn(models, batch)

    (loss, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(models)

    optimizers["repr"].update(grads["repr"])
    optimizers["pred"].update(grads["pred"])
    optimizers["dyn"].update(grads["dyn"])

    return loss, aux
