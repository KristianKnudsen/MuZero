"""Loss, optimisation, the self-play/train loop, checkpoints and a greedy agent."""
import time
from typing import Callable, Optional

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from muzero.config import MuZeroConfig
from muzero.game import Game
from muzero.mcts import make_batched_search
from muzero.network import MuZeroNet, init_params, make_network
from muzero.replay import Batch, ReplayBuffer
from muzero.selfplay import make_selfplay


def scale_gradient(x, scale):
    return x * scale + jax.lax.stop_gradient(x) * (1 - scale)


def make_loss(net: MuZeroNet, cfg: MuZeroConfig):
    K = cfg.unroll_steps

    def loss_fn(params, batch: Batch):
        def apply(*args, method):
            return net.apply({"params": params}, *args, method=method)

        s, logits, value = apply(batch.obs, method=MuZeroNet.initial_inference)
        pol_terms, val_terms, rew_terms = [], [], []

        def step_losses(k, logits, value):
            ce = optax.softmax_cross_entropy(logits, batch.target_policy[:, k])
            pol_terms.append(jnp.mean(ce * batch.policy_mask[:, k]))
            val_terms.append(jnp.mean((value - batch.target_value[:, k]) ** 2))

        step_losses(0, logits, value)
        for k in range(1, K + 1):
            s, reward, logits, value = apply(
                scale_gradient(s, 0.5), batch.actions[:, k - 1], method=MuZeroNet.recurrent_inference)
            step_losses(k, logits, value)
            rew_terms.append(jnp.mean((reward - batch.target_reward[:, k]) ** 2))

        # Initial step weighted 1, each unrolled step weighted 1/K (paper's gradient scaling).
        w = jnp.array([1.0] + [1.0 / K] * K)
        policy_loss = jnp.sum(w * jnp.stack(pol_terms))
        value_loss = jnp.sum(w * jnp.stack(val_terms))
        reward_loss = jnp.sum(w[1:] * jnp.stack(rew_terms))
        total = policy_loss + value_loss + reward_loss
        return total, dict(total=total, policy=policy_loss, value=value_loss, reward=reward_loss)

    return loss_fn


def make_optimizer(cfg: MuZeroConfig):
    schedule = optax.cosine_decay_schedule(cfg.learning_rate, cfg.lr_decay_steps, alpha=0.05)
    return optax.chain(optax.clip_by_global_norm(5.0),
                       optax.adamw(schedule, weight_decay=cfg.weight_decay))


def make_train_step(net, cfg, optimizer):
    loss_fn = make_loss(net, cfg)

    @jax.jit
    def train_step(params, opt_state, batch):
        grads, metrics = jax.grad(loss_fn, has_aux=True)(params, batch)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, metrics

    return train_step


# ---------------------------------------------------------------------------
# Acting with a trained model
# ---------------------------------------------------------------------------

def make_agent(game: Game, net: MuZeroNet, cfg: MuZeroConfig):
    """Greedy (no noise, temperature 0) batched agents.

    Returns (mcts_act, policy_act), each `(params, obs[B], legal[B]) -> actions[B]`.
    `policy_act` uses the raw policy network without search.
    """
    search = make_batched_search(net, cfg, game.num_actions, game.num_players)

    def mcts_act(params, obs, legal):
        keys = jax.random.split(jax.random.PRNGKey(0), obs.shape[0])
        res = search(params, obs, legal, keys, False)
        return jnp.argmax(jnp.where(legal, res.policy, -1.0), axis=-1)

    @jax.jit
    def policy_act(params, obs, legal):
        _, logits, _ = net.apply({"params": params}, obs, method=MuZeroNet.initial_inference)
        return jnp.argmax(jnp.where(legal, logits, -jnp.inf), axis=-1)

    return mcts_act, policy_act


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(path, params, cfg: MuZeroConfig):
    data = {"params": jax.device_get(params), "config": cfg.to_dict()}
    with open(path, "wb") as f:
        f.write(flax.serialization.msgpack_serialize(data))


def default_checkpoint(name="tictactoe"):
    """Your own trained model if it exists, else the one shipped in pretrained/."""
    import os
    own = os.path.join("checkpoints", f"{name}.msgpack")
    return own if os.path.exists(own) else os.path.join("pretrained", f"{name}.msgpack")


def load_checkpoint(path):
    with open(path, "rb") as f:
        data = flax.serialization.msgpack_restore(f.read())
    return data["params"], MuZeroConfig(**data["config"])


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def train(game: Game, cfg: MuZeroConfig,
          evaluate: Optional[Callable] = None, eval_every: int = 10,
          log: Callable = print):
    """Alternate batched self-play and training.

    `evaluate(params) -> (metrics_dict, done_bool)` is game-specific and optional;
    training stops early once it returns done=True.
    Returns (net, params, history).
    """
    net = make_network(game.num_actions, game.obs_shape, cfg)
    key = jax.random.PRNGKey(cfg.seed)
    key, init_key = jax.random.split(key)
    params = init_params(net, game.obs_shape, init_key)
    optimizer = make_optimizer(cfg)
    opt_state = optimizer.init(params)
    train_step = make_train_step(net, cfg, optimizer)
    selfplay = make_selfplay(game, net, cfg)
    buffer = ReplayBuffer(cfg, game.obs_shape, game.num_actions, game.max_moves, seed=cfg.seed)

    history = []
    start = time.time()
    for it in range(1, cfg.max_iterations + 1):
        key, sp_key = jax.random.split(key)
        traj = selfplay(params, sp_key)
        buffer.add(traj)

        metrics = None
        for _ in range(cfg.train_steps_per_iteration):
            batch = buffer.sample(cfg.batch_size)
            params, opt_state, metrics = train_step(params, opt_state, batch)

        entry = {"iteration": it, "games": it * cfg.num_parallel_games,
                 "time": round(time.time() - start, 1),
                 **{k: float(v) for k, v in metrics.items()}}
        done = False
        if evaluate is not None and (it % eval_every == 0 or it == cfg.max_iterations):
            eval_metrics, done = evaluate(params)
            entry.update(eval_metrics)
        history.append(entry)
        if it == 1 or it % eval_every == 0 or done:
            log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in entry.items()))
        if done:
            break
    return net, params, history
