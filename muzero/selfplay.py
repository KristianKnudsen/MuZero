"""Batched self-play: B games in parallel, fully jitted (vmap over games, scan over moves)."""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from muzero.config import MuZeroConfig
from muzero.game import Game
from muzero.mcts import make_search


class Trajectories(NamedTuple):
    """Arrays shaped [B, T, ...] with T = game.max_moves. Steps with valid=False are padding."""
    obs: jax.Array
    action: jax.Array
    reward: jax.Array        # reward for the player who took `action`
    policy: jax.Array        # MCTS visit distribution
    root_value: jax.Array    # MCTS root value (player-to-move POV)
    to_play: jax.Array
    valid: jax.Array


def make_selfplay(game: Game, net, cfg: MuZeroConfig) -> Callable:
    """Returns jitted `selfplay(params, key) -> Trajectories`."""
    search = jax.vmap(make_search(net, cfg, game.num_actions, game.num_players),
                      in_axes=(None, 0, 0, 0, None))
    B = cfg.num_parallel_games

    @jax.jit
    def selfplay(params, key):
        key, init_key = jax.random.split(key)
        states = jax.vmap(game.init)(jax.random.split(init_key, B))

        def move(carry, t):
            states, done, key = carry
            key, k_search, k_act = jax.random.split(key, 3)
            obs = jax.vmap(game.observation)(states)
            legal = jax.vmap(game.legal_actions)(states)
            legal = jnp.where(done[:, None], True, legal)  # finished games: any dummy action
            to_play = jax.vmap(game.to_play)(states)

            res = search(params, obs, legal, jax.random.split(k_search, B), True)
            sampled = jax.random.categorical(
                k_act, jnp.where(res.policy > 0, jnp.log(res.policy), -jnp.inf))
            greedy = jnp.argmax(res.policy, axis=-1)
            action = jnp.where(t < cfg.temperature_moves, sampled, greedy).astype(jnp.int32)

            next_states, reward, step_done = jax.vmap(game.step)(states, action)
            next_states = jax.tree_util.tree_map(
                lambda new, old: jnp.where(done.reshape((-1,) + (1,) * (new.ndim - 1)), old, new),
                next_states, states)
            out = Trajectories(
                obs=obs, action=action, reward=jnp.where(done, 0.0, reward),
                policy=res.policy, root_value=res.value, to_play=to_play, valid=~done)
            return (next_states, done | step_done, key), out

        _, traj = jax.lax.scan(move, (states, jnp.zeros(B, bool), key), jnp.arange(game.max_moves))
        return jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), traj)

    return selfplay
