# --- START OF FILE nn_handler.py ---

import flax.linen as nn
import jax
import jax.numpy as jnp
import chex
from typing import Tuple, Optional

from config import *

@chex.dataclass(frozen=True)
class NetworkOutputInitial:
    """Output of the initial inference step (h -> f)."""
    hidden_state: chex.Array # s0
    policy_logits: chex.Array # p0
    value: chex.Array         # v0 (scalar)

@chex.dataclass(frozen=True)
class NetworkOutputRecurrent:
    """Output of the recurrent inference step (g -> f)."""
    hidden_state: chex.Array # s_next
    reward: chex.Array         # r (scalar reward prediction)
    policy_logits: chex.Array # p_next
    value: chex.Array         # v_next (scalar)

class RepresentationNetwork(nn.Module):
    """Representation function (h): Observation -> Hidden State."""
    hidden_size: int
    intermediate_size: int = 64 # Small intermediate size

    @nn.compact
    def __call__(self, observation: chex.Array) -> chex.Array:
        x = observation
        x = nn.Dense(features=self.intermediate_size, name="h_dense_1")(x)
        x = nn.relu(x)
        x = nn.Dense(features=self.hidden_size, name="h_dense_final")(x) # Project to hidden state size
        return x

class DynamicsNetwork(nn.Module):
    """Dynamics function (g): (Hidden State, Action) -> (Reward, Next Hidden State)."""
    hidden_size: int
    num_actions: int
    action_embedding_size: int = 16 # Small embedding size
    intermediate_size: int = 64 # Small intermediate size

    # Define action embedding layer in setup for clarity
    def setup(self):
         self.action_embed_layer = nn.Embed(
             num_classes=self.num_actions,
             features=self.action_embedding_size,
             name="g_action_embed"
         )

    @nn.compact
    def __call__(self, hidden_state: chex.Array, action: chex.Array) -> Tuple[chex.Array, chex.Array]:
        action_embed = self.action_embed_layer(action.astype(jnp.int32))

        x = jnp.concatenate([hidden_state, action_embed], axis=-1)

        x = nn.Dense(features=self.intermediate_size, name="g_dense_1")(x)
        x = nn.relu(x)
        intermediate_features = x

        next_hidden_state = nn.Dense(features=self.hidden_size, name="g_dense_state_final")(intermediate_features)
        reward = nn.Dense(features=1, name="g_reward_head")(intermediate_features)
        reward = jnp.squeeze(reward, axis=-1) # Ensure scalar shape ()

        return reward, next_hidden_state

class PredictionNetwork(nn.Module):
    """Prediction function (f): Hidden State -> (Policy Logits, Value)."""
    num_actions: int
    intermediate_size: int = 64 # Small intermediate size

    @nn.compact
    def __call__(self, hidden_state: chex.Array) -> Tuple[chex.Array, chex.Array]:
        # Process hidden state
        x = nn.Dense(features=self.intermediate_size, name="f_dense_1")(hidden_state)
        x = nn.relu(x)

        # Policy head
        policy_logits = nn.Dense(features=self.num_actions, name="f_policy_head")(x)

        # Value head (Scalar)
        value = nn.Dense(features=1, name="f_value_head")(x)
        value = nn.tanh(value) # Bound value estimate to [-1, 1]
        value = jnp.squeeze(value, axis=-1) # Ensure scalar shape ()

        return policy_logits, value


class MuZeroNetwork(nn.Module):
    """Combines Representation, Dynamics, and Prediction networks."""
    hidden_size: int
    num_actions: int
    action_embedding_size: int = 16 # Small
    # Using simplified intermediate sizes from sub-modules
    representation_intermediate_size: int = 64
    dynamics_intermediate_size: int = 64
    prediction_intermediate_size: int = 64

    def setup(self):
        # Instantiate the sub-networks
        self.representation_net = RepresentationNetwork(
            hidden_size=self.hidden_size,
            intermediate_size=self.representation_intermediate_size,
            name="representation"
        )
        self.dynamics_net = DynamicsNetwork(
            hidden_size=self.hidden_size,
            num_actions=self.num_actions,
            action_embedding_size=self.action_embedding_size,
            intermediate_size=self.dynamics_intermediate_size,
            name="dynamics"
        )
        self.prediction_net = PredictionNetwork(
            num_actions=self.num_actions,
            intermediate_size=self.prediction_intermediate_size,
            name="prediction"
        )

    def initial_inference(self, observation: chex.Array) -> NetworkOutputInitial:
        """Representation + Prediction: h(o) -> s0, f(s0) -> p0, v0."""
        # Ensure observation has batch dimension if needed, or handle inside representation
        # if observation.ndim == 1:
        #     observation = jnp.expand_dims(observation, axis=0) # Example handling

        hidden_state = self.representation_net(observation)
        policy_logits, value = self.prediction_net(hidden_state)
        return NetworkOutputInitial(
            hidden_state=hidden_state,
            policy_logits=policy_logits,
            value=value
        )

    def recurrent_inference(self, hidden_state: chex.Array, action: chex.Array) -> NetworkOutputRecurrent:
        """Dynamics + Prediction: g(s, a) -> r, s_next, f(s_next) -> p_next, v_next."""
        reward, next_hidden_state = self.dynamics_net(hidden_state, action)
        policy_logits, value = self.prediction_net(next_hidden_state)
        return NetworkOutputRecurrent(
            hidden_state=next_hidden_state,
            reward=reward,
            policy_logits=policy_logits,
            value=value
        )

def init_network(
    key: chex.PRNGKey,
    hidden_size: int,
    num_actions: int,
    dummy_observation: chex.Array, # Need dummy input for shape inference
    action_embedding_size: int = 16,
    rep_inter_size: int = 64,
    dyn_inter_size: int = 64,
    pred_inter_size: int = 64,
) -> Tuple[MuZeroNetwork, dict]: # Return instance and variables (params dict)
    """Initializes the MuZeroNetwork."""
    network = MuZeroNetwork(
        hidden_size=hidden_size,
        num_actions=num_actions,
        action_embedding_size=action_embedding_size,
        representation_intermediate_size=rep_inter_size,
        dynamics_intermediate_size=dyn_inter_size,
        prediction_intermediate_size=pred_inter_size
    )
    # Initialize using initial_inference, provide PRNG key and dummy input
    # variables is a dict usually containing {'params': ..., 'batch_stats': ...}
    variables = network.init({'params': key}, dummy_observation, method=network.initial_inference)
    print("Network Initialized. Variable structure:")
    print(jax.tree_util.tree_map(lambda x: (x.shape, x.dtype), variables))
    return network, variables # Return instance and initialized variables