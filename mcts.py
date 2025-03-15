import jax
import jax.numpy as jnp
from typing import Dict, Tuple, NamedTuple, List, Optional, Any, Mapping
from functools import partial

# Define node structure as NamedTuple for JAX compatibility
class MCTSNode(NamedTuple):
    state: List[Any]  # Game state [turn, board]
    parent_id: Optional[int]  # ID of parent node (None for root)
    action: Optional[Tuple[int, int]]  # Action that led to this state (None for root)
    visits: int  # Number of visits
    value: float  # Accumulated value
    node_id: int  # Unique ID for this node

class MCTSTree:
    def __init__(self, initial_state):
        """Initialize MCTS tree with root node"""
        # Create root node
        self.root_id = 0
        self.next_id = 1
        
        # Dictionary mapping node_id -> MCTSNode
        self.nodes = {0: MCTSNode(
            state=initial_state,
            parent_id=None,
            action=None,
            visits=0,
            value=0.0,
            node_id=0
        )}
        
        # Dictionary mapping node_id -> {action -> child_id}
        self.children_map = {0: {}}
    
    def get_node(self, node_id):
        """Get node by ID"""
        return self.nodes[node_id]
    
    def get_children(self, node_id):
        """Get children map for a node"""
        return self.children_map.get(node_id, {})
    
    def ucb(self, node, parent, c_param=1.4, ucb_fn=None):
        """Calculate UCB score for a node using custom or default function"""
        if ucb_fn is not None:
            # Use the passed UCB function
            return ucb_fn(node, parent, c_param)
            
        # Default implementation
        if node.visits == 0:
            return jnp.inf
        
        player = node.state[0]  # 1 or -1
        value_term = player * (node.value / node.visits)
        
        # Note: this assumes parent visits > 0
        exploration_term = c_param * jnp.sqrt(jnp.log(parent.visits) / node.visits)
        
        return value_term + exploration_term
    
    def ucb_select_child(self, node_id, c_param=1.4, ucb_fn=None):
        """Select child with highest UCB value (not a pure function)"""
        children = self.get_children(node_id)
        if not children:
            return None
        
        parent = self.get_node(node_id)
        
        # Find best child using UCB
        best_action = None
        best_value = -jnp.inf
        
        for action, child_id in children.items():
            child = self.get_node(child_id)
            ucb_value = self.ucb(child, parent, c_param, ucb_fn)
            
            if ucb_value > best_value:
                best_value = ucb_value
                best_action = action
        
        return children[best_action] if best_action is not None else None
    
    def add_child(self, parent_id, child_state, action):
        """Add a child node - returns new child ID"""
        # Create new child node
        child_id = self.next_id
        self.next_id += 1
        
        # Store the new node
        self.nodes[child_id] = MCTSNode(
            state=child_state,
            parent_id=parent_id,
            action=action,
            visits=0,
            value=0.0,
            node_id=child_id
        )
        
        # Update children map
        if parent_id not in self.children_map:
            self.children_map[parent_id] = {}
        
        self.children_map[parent_id][action] = child_id
        self.children_map[child_id] = {}  # Initialize empty children map
        
        return child_id
    
    def update_stats(self, node_id, reward):
        """Update statistics for node and all its ancestors"""
        current_id = node_id
        
        # Follow path to root, updating each node
        while current_id is not None:
            node = self.get_node(current_id)
            
            # Create updated node
            updated_node = MCTSNode(
                state=node.state,
                parent_id=node.parent_id,
                action=node.action,
                visits=node.visits + 1,
                value=node.value + reward,
                node_id=node.node_id
            )
            
            # Update node in place
            self.nodes[current_id] = updated_node
            
            # Move to parent
            current_id = node.parent_id
    
    def get_best_action(self, node_id):
        """Get best action based on visit counts (for final move selection)"""
        children = self.get_children(node_id)
        if not children:
            return None
        
        # Find child with most visits
        best_action = None
        most_visits = -1
        
        for action, child_id in children.items():
            child = self.get_node(child_id)
            if child.visits > most_visits:
                most_visits = child.visits
                best_action = action
                
        return best_action

# JAX-optimized versions of key functions
@jax.jit
def default_ucb_jit(node_stats, parent_visits, player, c_param=1.4):
    """JIT-compiled UCB calculation"""
    visits, value = node_stats
    
    # Avoid division by zero
    safe_visits = jnp.maximum(visits, 1)
    value_term = player * (value / safe_visits)
    exploration_term = c_param * jnp.sqrt(jnp.log(parent_visits) / safe_visits)
    
    return value_term + exploration_term

def make_ucb_fn(jitted_fn):
    """Create a UCB function that can be passed to MCTS"""
    def ucb_fn(node, parent, c_param):
        # Extract node stats needed by the jitted function
        if hasattr(node, 'squared_value'):
            node_stats = (node.visits, node.value, node.squared_value)
        else:
            node_stats = (node.visits, node.value)
            
        player = node.state[0]
        parent_visits = parent.visits
        
        return jitted_fn(node_stats, parent_visits, player, c_param)
    
    return ucb_fn

# Pre-defined UCB functions ready to use
default_ucb = make_ucb_fn(default_ucb_jit)