# --- START OF FILE nn_handler.py ---

import flax.linen as nn
import jax
import jax.numpy as jnp
import chex
from typing import Tuple, Optional

# Assuming config.py is in the path and defines: IDT, FDT
from config import IDT, FDT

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

    def setup(self):
         # Use nn.Embed for action embeddings
         self.action_embed_layer = nn.Embed(
             num_embeddings=self.num_actions,
             features=self.action_embedding_size,
             name="g_action_embed"
             # embedding_init default is lecun_normal - usually fine
         )

    @nn.compact
    def __call__(self, hidden_state: chex.Array, action: chex.Array) -> Tuple[chex.Array, chex.Array]:
        # Ensure action is integer type for embedding lookup
        # Assuming action might be float if it comes from certain envs/sampling,
        # but embedding lookup requires int.
        action_embed = self.action_embed_layer(action.astype(jnp.int32))

        # Concatenate hidden state and action embedding
        x = jnp.concatenate([hidden_state, action_embed], axis=-1)

        # Pass through Dense layers
        x = nn.Dense(features=self.intermediate_size, name="g_dense_1")(x)
        x = nn.relu(x)
        intermediate_features = x # Reuse features for both heads

        # Reward head (predicts scalar reward)
        # Ensure the reward prediction layer doesn't conflict with state layer names
        reward = nn.Dense(features=1, name="g_reward_head")(intermediate_features)
        reward = jnp.squeeze(reward, axis=-1) # Ensure scalar shape () for unbatched case

        # Next hidden state head
        next_hidden_state = nn.Dense(features=self.hidden_size, name="g_dense_state_final")(intermediate_features)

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
        # value = nn.tanh(value) # Bound value estimate to [-1, 1] - common practice
        value = jnp.squeeze(value, axis=-1) # Ensure scalar shape () for unbatched case

        return policy_logits, value


class MuZeroNetwork(nn.Module):
    """Combines Representation, Dynamics, and Prediction networks."""
    hidden_size: int
    num_actions: int
    action_embedding_size: int = 16 # Small
    representation_intermediate_size: int = 64
    dynamics_intermediate_size: int = 64
    prediction_intermediate_size: int = 64

    def setup(self):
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

    # --- Combined Initialization Method (Alternative 1) ---
    def initialize_all(self, dummy_observation: chex.Array, dummy_action: chex.Array):
        """
        Executes all network paths necessary to initialize all parameters.
        The actual return values are ignored during `init`.
        Requires dummy observation and action with correct dtypes.
        """
        # Path 1: Representation -> Prediction (like initial_inference)
        # This creates Representation and Prediction parameters
        hidden_state = self.representation_net(dummy_observation)
        _ = self.prediction_net(hidden_state) # Call prediction

        # Path 2: Dynamics -> Prediction (like recurrent_inference)
        # Need a hidden state of the correct *shape* and *dtype* from Path 1
        # Create a zero-filled state matching the output of representation_net
        dummy_hidden_state = jnp.zeros_like(hidden_state)
        # This ensures Dynamics parameters (like embedding) are created
        _, next_hidden_state = self.dynamics_net(dummy_hidden_state, dummy_action)
        # This call to prediction_net is technically redundant for init,
        # but ensures the full recurrent path is traced if needed.
        _ = self.prediction_net(next_hidden_state)

        # Return a dummy value - it is ignored by network.init anyway
        return 0.0

# --- Simplified Initialization Function (Using Alternative 1) ---
def init_network(
    key: chex.PRNGKey,
    hidden_size: int,
    num_actions: int,
    dummy_observation: chex.Array, # Need dummy input for shape/dtype inference
    action_embedding_size: int = 16,
    rep_inter_size: int = 64,
    dyn_inter_size: int = 64,
    pred_inter_size: int = 64,
) -> Tuple[MuZeroNetwork, chex.ArrayTree]: # Return instance and full variables dict
    """Initializes the MuZeroNetwork using the combined initialize_all method."""
    network = MuZeroNetwork(
        hidden_size=hidden_size,
        num_actions=num_actions,
        action_embedding_size=action_embedding_size,
        representation_intermediate_size=rep_inter_size,
        dynamics_intermediate_size=dyn_inter_size,
        prediction_intermediate_size=pred_inter_size
    )

    # Provide RNGs for all collections needed by init (params, dropout)
    # You might need other RNG streams if using layers like nn.Dropout during init
    rng_keys = {'params': key, 'dropout': jax.random.PRNGKey(0)} # Use separate key if needed

    # Create a dummy action needed by initialize_all
    # Ensure dtype matches what DynamicsNetwork expects (int for embedding)
    dummy_action = jnp.array(0, dtype=IDT)

    # Call init ONCE using the initialize_all method
    variables = network.init(
        rng_keys,              # RNGs dictionary
        dummy_observation,     # First positional arg for initialize_all
        dummy_action,          # Second positional arg for initialize_all
        method=network.initialize_all # Target the new method
    )

    print("\nNetwork Initialized (via initialize_all). Final Variable structure:")
    # Print the structure of the *entire* variables dictionary returned by init
    # This might include 'params', 'batch_stats', etc. if those layers were used.
    print(jax.tree_util.tree_map(lambda x: (x.shape, x.dtype), variables))

    # Return the network instance and the full variables dictionary
    return network, variables

# --- END OF FILE nn_handler.py ---