import BatchedTreeHandler as bth
import jax.numpy as jnp
import jax
import jax.lax as lax
import tictaktoe as game
import NNHandler as nnh
import ReplayBufferHandler as rbh
from flax import nnx  # The Flax NNX API.
import optax

def create_games(batch_size):
    games = jnp.zeros((batch_size, 10), dtype=jnp.int32)
    for i in range(batch_size):
        state = game.generate_state()
        games = games.at[i].set(state)
    return games

@jax.jit
def select_action_and_targets(tree, rng_key, temperature: float):
    """
    Given a batched MCTS tree, compute the training targets and select an action.
    
    Args:
      tree: A TreeData object whose fields have shape (batch_size, ...).
            In particular, tree.children_visits and tree.children_q_values have shape 
            (batch_size, max_nodes, num_actions).
      rng_key: A JAX PRNGKey.
      temperature: Scalar float. Use a near-zero temperature (e.g., 1e-3) for near-greedy selection;
                   higher values yield more stochastic behavior.
    
    Returns:
      selected_actions: jnp.ndarray of shape (batch_size,) — the sampled actions.
      policy_target: jnp.ndarray of shape (batch_size, num_actions) — normalized visit counts.
      value_target: jnp.ndarray of shape (batch_size,) — weighted sum of root Q-values.
    """
    root_visits = tree.children_visits[:, bth.ROOT_INDEX, :]       # (batch_size, num_actions)
    root_q_values = tree.children_q_values[:, bth.ROOT_INDEX, :]     # (batch_size, num_actions)
    root_mask = tree.root_valid_actions

    visit_sum = jnp.sum(root_visits, axis=-1, keepdims=True) + 1e-8
    policy_target = root_visits / visit_sum           # (batch_size, num_actions)
    
    value_target = jnp.sum(root_q_values * policy_target, axis=-1)  # (batch_size,)
    
    logits = jnp.log(root_visits + 1e-8) / (temperature + 1e-8)
    logits = jnp.where(root_mask == 1, logits, -jnp.inf)
    
    keys = jax.random.split(rng_key, root_visits.shape[0])
    selected_actions = jax.vmap(jax.random.categorical)(keys, logits)
    
    return selected_actions, policy_target, value_target


def simulate_mcts(
    games,            # jnp.ndarray of shape (batch_size, state_dim)
    n_rollouts,       # int, how many MCTS iterations
    p_model, r_model, d_model,  # your nnx.Modules
    rng_key,
    temperature, # 0.1
    batch_size, # 1
    hidden_size, # 128
    max_nodes, #10000
    discount, #0.99
    action_dim, #9
    epsilon,
    alpha
):
    """
    Multi-step MCTS loop, with model calls outside of jit.
    Returns selected_actions: shape (batch_size,).
    """
    # 1) Create & init the batched tree
    tree = bth.create_tree(
        batch_size=batch_size,
        hidden_size=hidden_size,
        max_nodes=max_nodes,
        num_actions=action_dim
    )
    
    # get legal actions from environment
    legal_actions = jax.vmap(game.get_action_mask)(games)  # (batch_size, num_actions)

    # model calls outside jit
    s0, v0, p_logits = nnh.infer_root(r_model, p_model, {'obs': games})
    
    # jitted init step
    tree = bth.init_root(tree, legal_actions, s0, p_logits, rng=rng_key, epsilon=epsilon, alpha=alpha)

    def mcts_rollout_step(i, tree):
        leafs, leaf_hidden_states, actions, _ = bth.single_rollout(tree)
        s_k, r_hat, p_k, v_k = nnh.step_hidden_state(
            d_model, p_model,
            {'s': leaf_hidden_states, 'a': actions},
            action_dim
        )
        v_k = jnp.squeeze(v_k, axis=-1)
        tree, _ = bth.add_and_backprop(
            tree, leafs, actions, r_hat, s_k, p_k, v_k, discount, flip=True
        )
        return tree

    tree = lax.fori_loop(0, n_rollouts, mcts_rollout_step, tree)
    rng_key, subkey = jax.random.split(rng_key)
    return select_action_and_targets(tree, subkey, temperature=temperature)

simulate_mcts_jitted = jax.jit(simulate_mcts, static_argnames=['p_model', 'r_model', 'd_model'])


def make_move_masked(game_state, action, terminated):
    return lax.select(
        terminated == 1,
        game_state,  # unchanged if terminated
        game.make_move(game_state, action)  # otherwise move
    )

def check_game_state_masked(game_state, terminated):
    is_terminal, reward = game.check_game_state(game_state)
    return lax.select(terminated == 1, 1, is_terminal), reward

def step_round(games, terminated_games, n_rollouts, p_model, r_model, d_model, rng_key, temperature):
    
    selected_actions, policy_target, value_target = simulate_mcts_jitted(
        games, n_rollouts, p_model, r_model, d_model,
        rng_key=rng_key, temperature=temperature
    )

    games = jax.vmap(make_move_masked)(games, selected_actions, terminated_games)
    terminated, rewards = jax.vmap(check_game_state_masked)(games, terminated_games)

    return games, selected_actions, terminated, rewards, policy_target, value_target

step_round_jitted = jax.jit(step_round, static_argnames=['p_model', 'r_model', 'd_model'])

def simulate_games_batch(batch_size, replay_buffer, n_rollouts, p_model, r_model, d_model, rng_key, temperature):
    games = create_games(batch_size)
    terminated_games = jnp.zeros(batch_size, dtype=jnp.int32)

    while jnp.sum(terminated_games) < batch_size:
        temp_games, temp_t_mask = games, terminated_games
        games, selected_actions, terminated_games, rewards, policy_target, value_target = step_round_jitted(games, terminated_games, n_rollouts, p_model, r_model, d_model, rng_key, temperature)

        replay_buffer = rbh.add_games(replay_buffer, 
                                    obs=temp_games, 
                                    actions=selected_actions, 
                                    rewards=rewards,
                                    policies=policy_target,
                                    values=value_target,
                                    terminated_masks=temp_t_mask)
        
    return replay_buffer

def play_n_games_batches(n, 
                        batch_size, 
                        n_rollouts, 
                        p_model, r_model, d_model, 
                        rng_key, 
                        max_game_len, 
                        obs_dim, 
                        action_dim,
                        temperature):
    
    replay_buffer = rbh.create_batched_replay_buffer(batch_size=batch_size, buffer_size=n, max_game_len=max_game_len,obs_dim=obs_dim,num_actions=action_dim)
    for _ in range(n):
        replay_buffer = simulate_games_batch(batch_size=batch_size,
                                        replay_buffer=replay_buffer,
                                        n_rollouts=n_rollouts,
                                        p_model=p_model,
                                        r_model=r_model,
                                        d_model=d_model,
                                        rng_key=rng_key,
                                        temperature=temperature)
        replay_buffer = rbh.end_games_batch(replay_buffer)
    return replay_buffer