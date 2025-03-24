import jax
import jax.numpy as jnp
from flax import nnx
from functools import partial
import optax

class NNp(nnx.Module):
  
  def __init__(self, *, rngs: nnx.Rngs):
    # Define a fully connected network with no convolutional layers
    # Assuming input is already flattened or will be flattened before passing
    self.linear1 = nnx.Linear(784, 512, rngs=rngs)  # Assuming 28x28 input (e.g., MNIST)
    self.linear2 = nnx.Linear(512, 256, rngs=rngs)
    self.linear3 = nnx.Linear(256, 10, rngs=rngs)
    
  def __call__(self, x):
    x = x.reshape(x.shape[0], -1)  # flatten
    x = nnx.relu(self.linear1(x))
    x = nnx.relu(self.linear2(x))
    x = self.linear3(x)
    return x

# Function derived from https://flax.readthedocs.io/en/latest/mnist_tutorial.html

def loss_fn(model: NNp, batch):
    logits = model(batch['image'])
    loss = optax.softmax_cross_entropy_with_integer_labels(
        logits=logits, labels=batch['label']
    ).mean()
    return loss, logits

@nnx.jit
def train_step(model: NNp, optimizer: nnx.Optimizer, metrics: nnx.MultiMetric, batch):
    """Train for a single step."""
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(model, batch)
    metrics.update(loss=loss, logits=logits, labels=batch['label'])  # In-place updates.
    optimizer.update(grads)  # In-place updates.

@nnx.jit
def eval_step(model: NNp, metrics: nnx.MultiMetric, batch):
    loss, logits = loss_fn(model, batch)
    metrics.update(loss=loss, logits=logits, labels=batch['label'])  # In-place updates.

@nnx.jit
def pred_step(model: NNp, batch):
  logits = model(batch['image'])
  return logits.argmax(axis=1)
