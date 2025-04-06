# MuZeroCore.py

import jax
import jax.numpy as jnp
import jax.lax as lax
import optax
from flax import nnx  # The Flax NNX API.

import BatchedTreeHandler as bth
import NNHandler as nnh
import ReplayBufferHandler as rbh
import tictaktoe as game

from typing import NamedTuple

class ModelBundle(NamedTuple):
    """Grouping for MuZero's three model components (Representation, Prediction, Dynamics)."""
    r_model: nnx.Module
    p_model: nnx.Module
    d_model: nnx.Module

class MuZeroConfig(NamedTuple):
    """Holds static MuZero hyperparameters and sizes."""
    batch_size: int
    hidden_size: int
    max_nodes: int
    action_dim: int
    discount: float
    epsilon: float
    alpha: float
    temperature: float
    flip: bool
    d_noise: bool
    max_depth: int
    c1: float
    c2: float

def create_games(batch_size: int) -> jnp.ndarray:
    """
    Create an array of Tic-Tac-Toe states (or whichever game) with shape [batch_size, state_dim].
    """
    games = jnp.zeros((batch_size, 10), dtype=jnp.int32)
    for i in range(batch_size):
        state = game.generate_state()
        games = games.at[i].set(state)
    return games

#@jax.jit
def select_action_and_targets(tree: bth.TreeData,
                              rng_key: jnp.ndarray,
                              temperature: float):
    """
    Given a batched MCTS tree, compute the training targets and select an action.

    Args:
        tree: A TreeData object whose fields have shape (batch_size, ...).
        rng_key: A JAX PRNGKey.
        temperature: Controls how 'greedy' vs 'stochastic' the policy is.

    Returns:
        selected_actions: [batch_size] — the sampled actions.
        policy_target: [batch_size, num_actions] — normalized visit counts.
        value_target: [batch_size] — weighted sum of root Q-values.
    """
    root_visits = tree.children_visits[:, bth.ROOT_INDEX, :]      # (B, A)
    root_q_values = tree.children_q_values[:, bth.ROOT_INDEX, :]  # (B, A)
    root_mask = tree.root_valid_actions                           # (B, A)

    # Policy ~ normalized visit counts
    visit_sum = jnp.sum(root_visits, axis=-1, keepdims=True) + 1e-32
    policy_target = root_visits / visit_sum                       # (B, A)

    # Value ~ sum of root Q-values weighted by policy
    value_target = jnp.sum(root_q_values * policy_target, axis=-1)  # (B,)

    # Sample action from visits (logits ~ log(visits)/temperature)
    logits = jnp.log(root_visits + 1e-32) / (temperature + 1e-32)
    logits = jnp.where(root_mask == 1, logits, -jnp.inf)

    # Vmap a categorical draw per batch element
    keys = jax.random.split(rng_key, root_visits.shape[0])
    selected_actions = jax.vmap(jax.random.categorical)(keys, logits)

    return selected_actions, policy_target, value_target

def simulate_mcts_jitted(
    games: jnp.ndarray,         # (batch_size, state_dim)
    n_rollouts: int,
    models: ModelBundle,
    rng_key: jnp.ndarray,
    config: MuZeroConfig
):
    """
    Multi-step MCTS loop, with model calls outside of JIT.

    Returns:
        selected_actions: (batch_size,)
        policy_target: (batch_size, action_dim)
        value_target: (batch_size,)
    """
    # 1) Create & init the batched tree
    tree = bth.create_tree(
        batch_size=config.batch_size,
        hidden_size=config.hidden_size,
        max_nodes=config.max_nodes,
        num_actions=config.action_dim
    )

    # Get legal actions from environment
    legal_actions = jax.vmap(game.get_action_mask)(games)  # (B, A)

    # Model calls outside jit
    # Per the original code: infer_root(r_model, p_model, {'obs': games})
    s0, v0, p_logits = nnh.infer_root(models.r_model, models.p_model, {'obs': games})

    # Initialize the root node
    tree = bth.init_root(
        tree,
        root_valid_actions=legal_actions,
        hidden_states=s0,
        policy_logits=p_logits,
        rng=rng_key,
        d_noise=config.d_noise,           # the original code always did d_noise
        epsilon=config.epsilon,
        alpha=config.alpha
    )

    def mcts_rollout_step(i, tree_inner):
        leafs, leaf_hidden_states, actions, _ = bth.single_rollout(
            tree_inner,
            max_depth=config.max_depth,
            c1=config.c1,
            c2=config.c2
        )

        s_k, r_hat, p_k, v_k = nnh.step_hidden_state(
            models.d_model, models.p_model,
            {'s': leaf_hidden_states, 'a': actions},
            config.action_dim
        )
        # v_k has shape (B, 1), so we squeeze
        v_k = jnp.squeeze(v_k, axis=-1)

        # Backprop from newly added leaf
        tree_inner, _ = bth.add_and_backprop(
            tree_inner,
            leafs,
            actions,
            r_hat,
            s_k,
            p_k,
            v_k,
            discount=config.discount,
            flip=config.flip  # original code
        )
        return tree_inner

    # Repeat MCTS rollouts
    tree = lax.fori_loop(0, n_rollouts, mcts_rollout_step, tree)

    print(tree.children_prior[0][0])
    print(tree.children_visits[0][0]) # (batch_size, max_nodes, num_actions)

    # Final action selection
    rng_key, subkey = jax.random.split(rng_key)
    return select_action_and_targets(tree, subkey, config.temperature)

#simulate_mcts_jitted_0 = jax.jit(
#    simulate_mcts,
#    static_argnames=["models", "config"]
#)

def make_move_masked(game_state, action, terminated):
    """
    If the game is terminated, do nothing;
    else apply game.make_move to the environment state.
    """
    return lax.select(
        terminated == 1,
        game_state,
        game.make_move(game_state, action)
    )

def check_game_state_masked(game_state, terminated):
    """
    If game is terminated, is_terminal=1 & reward=0, else check environment.
    """
    is_terminal, reward = game.check_game_state(game_state)
    return lax.select(terminated == 1, 1, is_terminal), reward

def step_round(
    games: jnp.ndarray,
    terminated_games: jnp.ndarray,
    n_rollouts: int,
    models: ModelBundle,
    rng_key: jnp.ndarray,
    config: MuZeroConfig
):
    """
    One step of MCTS + environment transition in a batched environment.
    """
    selected_actions, policy_target, value_target = simulate_mcts_jitted(
        games, n_rollouts, models, rng_key, config
    )

    # Only update states that are not terminated
    games = jax.vmap(make_move_masked)(games, selected_actions, terminated_games)

    # Check whether new states are terminal
    terminated, rewards = jax.vmap(check_game_state_masked)(games, terminated_games)

    return games, selected_actions, terminated, rewards, policy_target, value_target

step_round_jitted = jax.jit(
    step_round,
    static_argnames=["models", "config"]
)

def simulate_games_batch(
    replay_buffer,
    n_rollouts: int,
    models: ModelBundle,
    rng_key: jnp.ndarray,
    config: MuZeroConfig
):
    """
    Runs a full batch of games, each until done, storing transitions into the replay buffer.
    """
    # Create batch_size states
    games = create_games(config.batch_size)
    terminated_games = jnp.zeros(config.batch_size, dtype=jnp.int32)

    while jnp.sum(terminated_games) < config.batch_size:
        temp_games, temp_t_mask = games, terminated_games

        (games,
         selected_actions,
         terminated_games,
         rewards,
         policy_target,
         value_target) = step_round_jitted(
            games,
            terminated_games,
            n_rollouts,
            models,
            rng_key,
            config
        )

        # Store the (obs, actions, reward...) from this environment step
        replay_buffer = rbh.add_games(
            replay_buffer,
            obs=temp_games,
            actions=selected_actions,
            rewards=rewards,
            policies=policy_target,
            values=value_target,
            terminated_masks=temp_t_mask
        )

    return replay_buffer

def play_n_games_batches(
    n: int,
    n_rollouts: int,
    models: ModelBundle,
    rng_key: jnp.ndarray,
    config: MuZeroConfig,
    max_game_len: int,
    obs_dim: int
):
    """
    Wrapper to run N games (batched) and fill up a replay buffer.

    Args:
      n: how many "games" (batches) total
      n_rollouts: MCTS rollouts
      models: ModelBundle with r_model, p_model, d_model
      rng_key: PRNG key
      config: MuZeroConfig with batch_size, discount, etc.
      max_game_len: length of each game
      obs_dim: dimension of environment state
    """
    # Create an empty replay buffer
    replay_buffer = rbh.create_batched_replay_buffer(
        batch_size=config.batch_size,
        buffer_size=n,
        max_game_len=max_game_len,
        obs_dim=obs_dim,
        num_actions=config.action_dim
    )

    # For each of the n "slots", we run a full batch of games
    for _ in range(n):
        replay_buffer = simulate_games_batch(
            replay_buffer,
            n_rollouts,
            models,
            rng_key,
            config
        )
        # Mark that these games are done and advance the buffer index
        replay_buffer = rbh.end_games_batch(replay_buffer)

    return replay_buffer
