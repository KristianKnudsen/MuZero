"""Monte Carlo Tree Search over the learned model.

The tree for one search lives in fixed-size arrays (one node is added per simulation),
so the whole search is a single jitted function that can be vmapped over many roots.

Value convention: every node value / edge Q is from the point of view of the player
to move at that node. For two-player games the backup flips sign at every ply:
    G(parent, a) = r(parent, a) + discount * (-G(child))
"""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from flax import struct

from muzero.config import MuZeroConfig
from muzero.network import MuZeroNet

ROOT = 0


class Tree(struct.PyTreeNode):
    node_visits: jax.Array   # [N]     visits of each node (including its own evaluation)
    node_value_sum: jax.Array  # [N]   sum of returns seen at the node (node's player POV)
    parent: jax.Array        # [N]
    action_from_parent: jax.Array  # [N]
    hidden: jax.Array        # [N, H]
    prior: jax.Array         # [N, A]
    children: jax.Array      # [N, A]  child node index or -1
    edge_visits: jax.Array   # [N, A]
    edge_value_sum: jax.Array  # [N, A]
    edge_reward: jax.Array   # [N, A]
    q_min: jax.Array         # []  running min/max of edge Q, for normalisation
    q_max: jax.Array         # []


class SearchResult(NamedTuple):
    policy: jax.Array        # [A] normalised root visit counts
    value: jax.Array         # []  root value estimate (root player's POV)
    raw_value: jax.Array     # []  network value at the root before search


def _masked_softmax(logits, mask):
    logits = jnp.where(mask, logits, -jnp.inf)
    return jax.nn.softmax(logits)


def make_search(net: MuZeroNet, cfg: MuZeroConfig, num_actions: int, num_players: int) -> Callable:
    """Returns `search(params, obs, legal_mask, key, add_noise) -> SearchResult` for ONE root.

    Use `jax.vmap(search, in_axes=(None, 0, 0, 0, None))` for a batch of roots.
    """
    num_nodes = cfg.num_simulations + 1
    sign = -1.0 if num_players == 2 else 1.0

    def initial(params, obs):
        return net.apply({"params": params}, obs, method=MuZeroNet.initial_inference)

    def recurrent(params, s, a):
        return net.apply({"params": params}, s, a, method=MuZeroNet.recurrent_inference)

    def ucb_scores(tree: Tree, node, root_legal):
        n_visits = tree.node_visits[node].astype(jnp.float32)
        e_visits = tree.edge_visits[node].astype(jnp.float32)
        node_mean = tree.node_value_sum[node] / n_visits
        # Unvisited edges get the node's own value estimate (parent-value FPU).
        q = jnp.where(e_visits > 0, tree.edge_value_sum[node] / jnp.maximum(e_visits, 1.0), node_mean)
        span = tree.q_max - tree.q_min
        q_norm = jnp.where(span > 0, jnp.clip((q - tree.q_min) / jnp.where(span > 0, span, 1.0), 0.0, 1.0), 0.5)
        pb_c = cfg.pb_c_init + jnp.log((n_visits + cfg.pb_c_base + 1.0) / cfg.pb_c_base)
        u = tree.prior[node] * jnp.sqrt(n_visits) * pb_c / (1.0 + e_visits)
        scores = q_norm + u
        # Only the root knows the real legal moves; deeper nodes rely on the learned model.
        return jnp.where((node == ROOT) & ~root_legal, -jnp.inf, scores)

    def simulate(params, root_legal, sim, tree: Tree) -> Tree:
        # 1. Selection: descend until we pick an edge with no child yet.
        def sel_cond(state):
            return state[2]

        def sel_body(state):
            node, _, _ = state
            action = jnp.argmax(ucb_scores(tree, node, root_legal)).astype(jnp.int32)
            child = tree.children[node, action]
            has_child = child >= 0
            return jnp.where(has_child, child, node), action, has_child

        leaf_parent, action, _ = jax.lax.while_loop(
            sel_cond, sel_body, (jnp.int32(ROOT), jnp.int32(0), jnp.bool_(True)))

        # 2. Expansion with the learned model.
        new = sim + 1
        s, reward, logits, value = recurrent(params, tree.hidden[leaf_parent], action)
        tree = tree.replace(
            children=tree.children.at[leaf_parent, action].set(new),
            edge_reward=tree.edge_reward.at[leaf_parent, action].set(reward),
            hidden=tree.hidden.at[new].set(s),
            prior=tree.prior.at[new].set(jax.nn.softmax(logits)),
            parent=tree.parent.at[new].set(leaf_parent),
            action_from_parent=tree.action_from_parent.at[new].set(action),
            node_visits=tree.node_visits.at[new].set(1),
            node_value_sum=tree.node_value_sum.at[new].set(value),
        )

        # 3. Backup from the new node to the root.
        def back_cond(state):
            return state[0] != ROOT

        def back_body(state):
            child, g, t = state
            p = t.parent[child]
            a = t.action_from_parent[child]
            g = t.edge_reward[p, a] + cfg.discount * sign * g
            ev = t.edge_visits[p, a] + 1
            ew = t.edge_value_sum[p, a] + g
            q = ew / ev
            t = t.replace(
                edge_visits=t.edge_visits.at[p, a].set(ev),
                edge_value_sum=t.edge_value_sum.at[p, a].set(ew),
                node_visits=t.node_visits.at[p].add(1),
                node_value_sum=t.node_value_sum.at[p].add(g),
                q_min=jnp.minimum(t.q_min, q),
                q_max=jnp.maximum(t.q_max, q),
            )
            return p, g, t

        _, _, tree = jax.lax.while_loop(back_cond, back_body, (new, value, tree))
        return tree

    def search(params, obs, legal, key, add_noise) -> SearchResult:
        legal = legal.astype(bool)
        s0, logits, v0 = initial(params, obs)
        prior = _masked_softmax(logits, legal)

        # Dirichlet noise over legal actions only.
        g = jax.random.gamma(key, cfg.dirichlet_alpha, shape=(num_actions,))
        g = jnp.where(legal, g, 0.0)
        noise = g / jnp.maximum(g.sum(), 1e-12)
        noisy = (1 - cfg.dirichlet_fraction) * prior + cfg.dirichlet_fraction * noise
        prior = jnp.where(add_noise, noisy, prior)

        hidden_size = s0.shape[-1]
        tree = Tree(
            node_visits=jnp.zeros(num_nodes, jnp.int32).at[ROOT].set(1),
            node_value_sum=jnp.zeros(num_nodes, jnp.float32).at[ROOT].set(v0),
            parent=jnp.full(num_nodes, -1, jnp.int32),
            action_from_parent=jnp.full(num_nodes, -1, jnp.int32),
            hidden=jnp.zeros((num_nodes, hidden_size), jnp.float32).at[ROOT].set(s0),
            prior=jnp.zeros((num_nodes, num_actions), jnp.float32).at[ROOT].set(prior),
            children=jnp.full((num_nodes, num_actions), -1, jnp.int32),
            edge_visits=jnp.zeros((num_nodes, num_actions), jnp.int32),
            edge_value_sum=jnp.zeros((num_nodes, num_actions), jnp.float32),
            edge_reward=jnp.zeros((num_nodes, num_actions), jnp.float32),
            q_min=jnp.float32(jnp.inf),
            q_max=jnp.float32(-jnp.inf),
        )
        tree = jax.lax.fori_loop(
            0, cfg.num_simulations, lambda i, t: simulate(params, legal, i, t), tree)

        visits = tree.edge_visits[ROOT].astype(jnp.float32)
        policy = visits / jnp.maximum(visits.sum(), 1.0)
        value = tree.node_value_sum[ROOT] / tree.node_visits[ROOT]
        return SearchResult(policy=policy, value=value, raw_value=v0)

    return search


def make_batched_search(net, cfg, num_actions, num_players):
    """Jitted search over a batch of roots: (params, obs[B], legal[B], keys[B], add_noise)."""
    search = make_search(net, cfg, num_actions, num_players)
    return jax.jit(jax.vmap(search, in_axes=(None, 0, 0, 0, None)))
