from flax import struct
import jax.numpy as jnp
import chex 
import jax

IDT = jnp.int32
FDT = jnp.float32

idt = IDT
fdt = FDT

ROOT_INDEX: int = 0
NO_PARENT: int = -1
UNVISITED: int = -1

@chex.dataclass(frozen=True)
class TreeStructureConfig:
    hidden_size: int
    max_nodes: int
    num_actions: int

@chex.dataclass(frozen=True)
class DirichletConfig:
    dirichlet_alpha: chex.Scalar  # Noise parameter
    dirichlet_epsilon: chex.Scalar  # Noise mixing fraction

@chex.dataclass(frozen=True)
class PuctConfig:
    """Configuration constants for the PUCT calculation."""
    c1: chex.Scalar
    c2: chex.Scalar
    
@chex.dataclass(frozen=True)
class SearchConfig:
    num_simulations: int
    c_puct: chex.Scalar   # Exploration constant
    discount: chex.Scalar  # Gamma for backup

@chex.dataclass(frozen=True)
class RootData:
    """Holds the data required to initialize the root of a new search."""
    hidden_state: chex.Array
    policy_logits: chex.Array
    value: chex.Array
    valid_actions_mask: chex.Array

@chex.dataclass(frozen=True)
class NodeExpansionData:
    """Holds the necessary data to expand a new node in the tree."""
    parent_idx: IDT               # Index of the node being expanded from
    action: IDT                   # Action taken from parent_idx to reach this new node
    reward: FDT                   # Immediate reward received for taking the action
    hidden_state: chex.Array      # Shape (hidden_size,) - Network's state prediction
    policy_logits: chex.Array     # Shape (num_actions,) - Network's policy prediction
    value: FDT                    # Shape () - Network's value prediction for the new state

@chex.dataclass(frozen=True)
class BackConfig:
    discount: FDT
    two_player_game: bool

@chex.dataclass(frozen=True)
class PathData:
    path_nodes: chex.Array      # Shape=(max_nodes,), dtype=IDT
    path_actions: chex.Array    # Shape=(max_nodes,), dtype=IDT
    path_length: IDT            # Scalar int, 0 <= path_length <= max_nodes
<<<<<<< HEAD
    value_to_backup: FDT        # Scalar float
=======
    value_to_backup: FDT        # Scalar float

@chex.dataclass(frozen=True)
class BufferConfig:
    buffer_size: int
    max_game_len: int
    obs_dim: int
    # Either onehot encoded or integer
    num_actions: int
>>>>>>> eaa4af4 (asd)
