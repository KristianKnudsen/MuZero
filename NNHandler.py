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

class NNp(nnx.Module):
  
  def __init__(self, *, rngs: nnx.Rngs, hidden_size, n_actions):
    # Define a fully connected network with no convolutional layers
    # Assuming input is already flattened or will be flattened before passing
    self.linear1 = nnx.Linear(hidden_size, 56, rngs=rngs)  # Assuming 28x28 input (e.g., MNIST)
    self.linear2 = nnx.Linear(56, 72, rngs=rngs)
    self.value = nnx.Linear(72, 1, rngs=rngs)
    self.policy = nnx.Linear(72, n_actions, rngs=rngs)
    
  # Forward pass
  def __call__(self, x):
    x = x.reshape(x.shape[0], -1)
    x = nnx.relu(self.linear1(x))
    x = nnx.relu(self.linear2(x))
    
    policy_logits = self.policy(x)  # shape: (batch_size, num_actions)
    value = self.value(x)           # shape: (batch_size, 1)
    
    return policy_logits, value

# Function derived from https://flax.readthedocs.io/en/latest/mnist_tutorial.html

def loss_fn(model: NNp, batch):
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
def train_step(model: NNp, optimizer: nnx.Optimizer, metrics: nnx.MultiMetric, batch):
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
def eval_step(model: NNp, metrics: nnx.MultiMetric, batch):
    loss, (policy_logits, value) = loss_fn(model, batch)
    
    metrics.update(
        loss=loss,
        policy_logits=policy_logits,
        policy_labels=batch['policy_target'],
        value=value,
        value_target=batch['value_target'],
    )

@nnx.jit
def pred_step(model: NNp, batch):
    policy_logits, value = model(batch['image'])
    action = policy_logits.argmax(axis=1)
    return action, value

