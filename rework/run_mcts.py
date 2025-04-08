import jax
import jax.numpy as jnp
import chex
from functools import partial
from typing import Callable

# ... (Imports and Dataclasses: MCTSConfig, SimulationStepConfig, SimulationLoopState, MCTSInput) ...
from config import *
from tree_handler import *

@chex.dataclass(frozen=True)
class MCTSConfig:
    """Bundles dynamic configuration needed for run_mcts."""
    # Note: TreeStructureConfig elements (hidden_size, num_actions, max_nodes)
    # are passed statically if needed for array shapes during JIT.
    puct_config: PuctConfig
    dirichlet_config: DirichletConfig
    backup_config: BackConfig
    num_simulations: int

# Added SimulationStepConfig dataclass
@chex.dataclass(frozen=True)
class SimulationStepConfig:
    """Configuration passed dynamically to each simulation step's body function."""
    backup_config: BackConfig
    puct_config: PuctConfig

@chex.dataclass(frozen=True)
class SimulationLoopState:
    """State carried through the simulation loop (excluding PRNG key)."""
    tree: TreeData
    network_state: chex.ArrayTree # Represents the full NNX module state

# Added MCTSInput dataclass
@chex.dataclass(frozen=True)
class MCTSInput:
    """Bundles the primary dynamic inputs for the run_mcts function."""
    initial_network_state: chex.ArrayTree
    root_observation: chex.Array
    root_valid_mask: chex.Array
    mcts_config: MCTSConfig # Contains dynamic configs like PUCT, Dirichlet, etc.

# --- Helper Functions (_select_leaf, _simulation_step remain the same) ---
#@jax.jit
def _select_leaf(tree: TreeData, puct_config: PuctConfig) -> tuple[IDT, IDT, chex.Array, chex.Array, IDT]:
    # ... (Implementation is unchanged) ...
    max_nodes = tree.max_nodes
    current_node_idx = jnp.array(ROOT_INDEX, dtype=IDT)
    path_nodes = jnp.full((max_nodes,), UNVISITED, dtype=IDT)
    path_actions = jnp.full((max_nodes,), UNVISITED, dtype=IDT)
    path_length = jnp.array(0, dtype=IDT)
    select_state = (current_node_idx, path_nodes, path_actions, path_length)

    def select_cond_fn(s_state):
        curr_idx, _, _, _ = s_state
        best_action = select_best_child(tree, curr_idx, puct_config)
        child_idx = tree.children_idx[curr_idx, best_action]
        is_valid_node = curr_idx < tree.next_node_index
        return (child_idx != UNVISITED) & is_valid_node

    def select_body_fn(s_state):
        curr_idx, p_nodes, p_actions, p_len = s_state
        best_action = select_best_child(tree, curr_idx, puct_config)
        next_node_idx = tree.children_idx[curr_idx, best_action]
        p_nodes = p_nodes.at[p_len].set(curr_idx)
        p_actions = p_actions.at[p_len].set(best_action)
        p_len += 1
        curr_idx = next_node_idx
        return (curr_idx, p_nodes, p_actions, p_len)

    final_select_state = jax.lax.while_loop(select_cond_fn, select_body_fn, select_state)
    leaf_node_idx, final_path_nodes, final_path_actions, final_path_length = final_select_state
    action_to_expand = select_best_child(tree, leaf_node_idx, puct_config)
    return leaf_node_idx, action_to_expand, final_path_nodes, final_path_actions, final_path_length

#@partial(jax.jit, static_argnames=("network_apply_recurrent_fn",))
def _simulation_step(
    sim_idx: int,
    loop_carry: tuple[SimulationLoopState, chex.PRNGKey],
    network_apply_recurrent_fn: Callable, # Pass the function directly
    step_config: SimulationStepConfig      # Pass the config bundle
) -> tuple[SimulationLoopState, chex.PRNGKey]:
    """Performs one MCTS simulation: Select, Expand+Eval, Backup."""
    loop_state, key = loop_carry # Unpack state and key
    tree = loop_state.tree

    jax.debug.print("0. SimIDX: {}", sim_idx)
    jax.debug.print("1. visit at the start: {}", tree.children_visits[ROOT_INDEX])    

    current_network_state = loop_state.network_state

    # Manage keys for this step
    # Split key for network call (if needed) and potentially other stochastic parts
    key, net_key = jax.random.split(key)

    # --- 1. Selection ---
    # Determines the path down the tree to an unvisited edge
    leaf_node_idx, action_to_expand, path_nodes, path_actions, selection_path_length = _select_leaf(
        tree, step_config.puct_config
    )
    
    # Note: path_nodes/actions[0...selection_path_length-1] contains the steps *before* reaching leaf_node_idx

    # --- 2. Expansion & Evaluation ---
    leaf_hidden_state = tree.hidden_states[leaf_node_idx]

    # --- Network Call (Dummy or Real) ---
    # This call predicts the outcome of taking action_to_expand from leaf_node_idx
    # network_output_rec, updated_network_state = network_apply_recurrent_fn(
    #     current_network_state, leaf_hidden_state, action_to_expand, rngs={'dropout': net_key}
    # )
    # next_hidden_state = network_output_rec.hidden_state
    # reward_pred = network_output_rec.reward
    # policy_logits = network_output_rec.policy_logits
    # value_pred = network_output_rec.value # Value V(s') of the predicted next state
    # --- End Network Call ---

    # --- Dummy Network Output (REMOVE LATER) ---
    next_hidden_state = jnp.zeros_like(leaf_hidden_state) # Dummy next state
    reward_pred = jnp.array(0.0, dtype=FDT)           # Dummy reward for transition
    policy_logits = jnp.zeros(tree.num_actions, dtype=FDT)# Dummy policy for next state
    value_pred = jnp.array(0.0, dtype=FDT)            # Dummy value V(s') for next state
    updated_network_state = current_network_state        # Dummy network state update (pass through)
    # --- End Dummy Output ---

    # Prepare data for expanding the new node based on network predictions
    expansion_data = NodeExpansionData(
        parent_idx=leaf_node_idx,           # Node we are expanding from
        action=action_to_expand,            # Action taken from parent
        reward=reward_pred,                 # Predicted reward for taking action
        hidden_state=next_hidden_state,     # Predicted state s' after action
        policy_logits=policy_logits,        # Predicted policy p' from s'
        value=value_pred                    # Predicted value v' from s'
    )
    # Expand the tree, adding the new node. Returns the updated tree
    # and the predicted value v' of the new node, which is used for backup.
    tree, value_for_backup = expand_node(tree, expansion_data)

    # --- 3. Backup ---
    # The backup path needs to include the final step taken during this simulation:
    # from leaf_node_idx via action_to_expand to the newly created node.
    # We add this final step to the path recorded during selection.

    # Use .at[].set() for JAX-compatible immutable updates
    backup_path_nodes = path_nodes.at[selection_path_length].set(leaf_node_idx)
    backup_path_actions = path_actions.at[selection_path_length].set(action_to_expand)
    # The length of the path used for backup includes this final step
    backup_path_length = selection_path_length + 1

    jax.debug.print("2. backup path length: {}", backup_path_length)

    # Prepare the data bundle for the backup function
    backup_request = PathData(
        path_nodes=backup_path_nodes,         # Nodes including the leaf
        path_actions=backup_path_actions,     # Actions including the action_to_expand
        path_length=backup_path_length,       # Length including the final step
        value_to_backup=value_for_backup      # Value V(s') of the newly expanded node
    )

    # Perform the backup along the path defined in backup_request
    # This updates Q-values and increments visit counts along the backup path
    tree = backup(tree, backup_request, step_config.backup_config)

    # --- Prepare state for next loop iteration ---
    # Create the next state bundle, including the updated tree and network state
    next_loop_state = SimulationLoopState(tree=tree, network_state=updated_network_state)
    jax.debug.print("3. Visit at end: {}", tree.children_visits[ROOT_INDEX])

    # Return the state bundle and the *next* PRNG key for the fori_loop carry
    return (next_loop_state, key)


# --- Main MCTS Function ---

"""@partial(
    jax.jit,
    static_argnames=(
        "network_apply_initial_fn",
        "network_apply_recurrent_fn",
        "hidden_size",
        "num_actions",
        "max_nodes"
    )
)"""
def run_mcts(
    mcts_input: MCTSInput,
    key: chex.PRNGKey,
    network_apply_initial_fn: Callable,
    network_apply_recurrent_fn: Callable,
    hidden_size: int,
    num_actions: int,
    max_nodes: int,
) -> tuple[chex.Array, TreeData, chex.ArrayTree]:
    """Runs MCTS search using NNX conventions."""
    initial_network_state = mcts_input.initial_network_state
    root_observation = mcts_input.root_observation
    root_valid_mask = mcts_input.root_valid_mask
    mcts_config = mcts_input.mcts_config

    key, init_key, noise_key, loop_key = jax.random.split(key, 4)

    # --- 1. Initial Inference ---
    # network_output_init, updated_network_state_after_init = network_apply_initial_fn(...)
    hidden_state_root = jnp.zeros((hidden_size,), dtype=FDT)      # Dummy
    policy_logits_root = jnp.zeros((num_actions,), dtype=FDT) # Dummy
    value_root = jnp.array(0.0, dtype=FDT)                   # Dummy
    updated_network_state_after_init = initial_network_state # Dummy

    root_data = RootData(
        hidden_state=hidden_state_root, policy_logits=policy_logits_root,
        value=value_root, valid_actions_mask=root_valid_mask.astype(IDT)
    )

    # --- 2. Tree Init ---
    # Use keyword arguments for chex.dataclass initialization
    temp_tree_structure = TreeStructureConfig(
        hidden_size=hidden_size,  # Use keyword
        max_nodes=max_nodes,      # Use keyword
        num_actions=num_actions   # Use keyword
    )
    tree = create_tree(temp_tree_structure)
    tree = reset_tree(tree, root_data)
    tree = add_dirichlet_noise(tree, mcts_config.dirichlet_config, noise_key)

    # --- 3. Simulation Loop ---
    step_config = SimulationStepConfig(
        backup_config=mcts_config.backup_config,
        puct_config=mcts_config.puct_config
    )
    sim_step_partial = partial(
        _simulation_step,
        network_apply_recurrent_fn=network_apply_recurrent_fn,
        step_config=step_config
    )
    loop_init_carry = (
        SimulationLoopState(tree=tree, network_state=updated_network_state_after_init),
        loop_key
    )
    final_loop_carry = jax.lax.fori_loop(
        0, mcts_config.num_simulations, sim_step_partial, loop_init_carry
    )

    # --- Extract final state ---
    final_loop_state, _ = final_loop_carry
    final_tree = final_loop_state.tree
    final_network_state = final_loop_state.network_state

    # --- 4. Calculate Policy ---
    root_visits = final_tree.children_visits[ROOT_INDEX]
    total_root_visits = jnp.sum(root_visits)
    policy_probs = jnp.where(
        root_valid_mask,
        root_visits / jnp.maximum(total_root_visits, 1.0),
        0.0
    ).astype(FDT)
    policy_probs = policy_probs / jnp.maximum(jnp.sum(policy_probs), jnp.finfo(FDT).tiny)

    return policy_probs, final_tree, final_network_state