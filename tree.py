import jax
import jax.numpy as jnp
from typing import NamedTuple, Tuple, Dict, Any, Optional, List
from functools import partial

ROOT_INDEX = 0
NO_PARENT = -1
UNVISITED = -1

class MCTSTree:
    def __init__(self, batch_size=1, max_nodes=1000, num_actions=9):
        self.batch_size = batch_size
        self.max_nodes = max_nodes
        self.num_actions = num_actions

        self.node_visits = jnp.zeros((batch_size, max_nodes), dtype=jnp.int32)
        self.node_values = jnp.zeros((batch_size, max_nodes), dtype=jnp.float32)
        self.parents = jnp.full((batch_size, max_nodes), NO_PARENT, dtype=jnp.int32)
        self.action_from_parent = jnp.zeros((batch_size, max_nodes), dtype=jnp.int32)

        self.children_index = jnp.full((batch_size, max_nodes, num_actions), UNVISITED, dtype=jnp.int32)
        self.children_visits = jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.int32)
        self.children_values = jnp.zeros((batch_size, max_nodes, num_actions), dtype=jnp.float32)

        self.states = None

        self.next_node_index = jnp.ones((batch_size,), dtype=jnp.int32)
        self.is_initialized = jnp.zeros((batch_size,), dtype=jnp.bool_)
    
    def ucb(node, c_param=1.4):
        pass
    
    def ucb_get_child(children, ucb_function=None):
        pass
    
    def add_child(node, child_state, action):
        pass
    
    def update_child(node, child):
        pass

    def update(node, reward):
        pass
