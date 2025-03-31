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
    self.linear1 = nnx.Linear(hidden_size, 56, rngs=rngs)  # Assuming 28x28 input (e.g., MNIST)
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
    self.linear1 = nnx.Linear(hidden_size+action_dim, 560, rngs=rngs)  # Assuming 28x28 input (e.g., MNIST)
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


# Function derived from https://flax.readthedocs.io/en/latest/mnist_tutorial.html

def loss_fn(model: Prediction_nn, batch):
    policy_logits, value = model(batch['image'])
    
    # Policy loss: classification
    policy_loss = optax.softmax_cross_entropy_with_integer_labels(
        logits=policy_logits, labels=batch['policy_target']
    ).mean()

    # Value loss: regression (MSE or L2)
    value_loss = jnp.mean((value.squeeze() - batch['value_target']) ** 2)

    total_loss = policy_loss + value_loss
    return total_loss, (policy_logits, value)


@nnx.jit
def train_step(model: Prediction_nn, optimizer: nnx.Optimizer, metrics: nnx.MultiMetric, batch):
    """Train for a single step."""
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (loss, (policy_logits, value)), grads = grad_fn(model, batch)

    # Log everything separately
    metrics.update(
        loss=loss,
        policy_logits=policy_logits,
        policy_labels=batch['policy_target'],
        value=value,
        value_target=batch['value_target'],
    )
    
    optimizer.update(grads)

@nnx.jit
def eval_step(model: Prediction_nn, metrics: nnx.MultiMetric, batch):
    loss, (policy_logits, value) = loss_fn(model, batch)
    
    metrics.update(
        loss=loss,
        policy_logits=policy_logits,
        policy_labels=batch['policy_target'],
        value=value,
        value_target=batch['value_target'],
    )

@nnx.jit
def pred_step(model: Prediction_nn, batch):
    policy_logits, value = model(batch['image'])
    action = policy_logits.argmax(axis=1)
    return action, value

