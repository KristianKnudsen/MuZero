import jax
import jax.numpy as jnp
import chex
from functools import partial
from typing import Callable, Tuple

from config import *
from tree_handler import *
# Assuming nn_handler provides NetworkOutputInitial, NetworkOutputRecurrent
from nn_handler import NetworkOutputInitial, NetworkOutputRecurrent


@chex.dataclass(frozen=True)
class MCTSConfig:
    """Bundles dynamic configuration needed for run_mcts."""
    puct_config: PuctConfig
    dirichlet_config: DirichletConfig
    backup_config: BackConfig
    num_simulations: int

@chex.dataclass(frozen=True)
class SimulationStepConfig:
    """Configuration passed dynamically to each simulation step's body function."""
    backup_config: BackConfig
    puct_config: PuctConfig

@chex.dataclass(frozen=True)
class SimulationLoopState:
    """State carried through the simulation loop (excluding PRNG key)."""
    tree: TreeData
    network_variables: chex.ArrayTree # <<< RENAMED field >>>

@chex.dataclass(frozen=True)
class MCTSInput:
    """Bundles the primary dynamic inputs for the run_mcts function."""
    initial_network_variables: chex.ArrayTree # <<< RENAMED field >>>
    root_observation: chex.Array
    root_valid_mask: chex.Array
    mcts_config: MCTSConfig

# Type hint for the network apply functions
NetworkApplyFn = Callable[..., Tuple[chex.ArrayTree, chex.ArrayTree]] # Returns (NetworkOutput, updated_vars)

# --- Helper Functions ---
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
        # Ensure child index is valid before proceeding (avoids issues if max_nodes is reached)
        # Although expand should ideally handle this, double-checking here adds safety.
        is_child_valid = child_idx < max_nodes
        return (child_idx != UNVISITED) & is_valid_node & is_child_valid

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


@partial(jax.jit, static_argnames=("network_apply_recurrent_fn",)) # Keep JIT for the step
def _simulation_step(
    sim_idx: int,
    loop_carry: tuple[SimulationLoopState, chex.PRNGKey],
    network_apply_recurrent_fn: NetworkApplyFn, # Use the refined type hint
    step_config: SimulationStepConfig
) -> tuple[SimulationLoopState, chex.PRNGKey]:
    """Performs one MCTS simulation: Select, Expand+Eval, Backup."""
    loop_state, key = loop_carry
    tree = loop_state.tree
    # Get current network variables from the loop state
    current_network_variables = loop_state.network_variables # <<< UPDATED access >>>

    #jax.debug.print("0. SimIDX: {}", sim_idx)
    #jax.debug.print("1. visit at the start: {}", tree.children_visits[ROOT_INDEX])

    step_key, key = jax.random.split(key)

    # --- 1. Selection ---
    leaf_node_idx, action_to_expand, path_nodes, path_actions, selection_path_length = _select_leaf(
        tree, step_config.puct_config
    )

    # --- 2. Expansion & Evaluation ---
    leaf_hidden_state = tree.hidden_states[leaf_node_idx]

    rngs_dict = {'dropout': step_key}
    network_output_rec, updated_network_variables = network_apply_recurrent_fn(
         current_network_variables, leaf_hidden_state, action_to_expand, rngs=rngs_dict
    )
    next_hidden_state = network_output_rec.hidden_state
    reward_pred = network_output_rec.reward.astype(FDT)
    policy_logits = network_output_rec.policy_logits
    value_pred = network_output_rec.value.astype(FDT)

    expansion_data = NodeExpansionData(
        parent_idx=leaf_node_idx,
        action=action_to_expand,
        reward=reward_pred,
        hidden_state=next_hidden_state,
        policy_logits=policy_logits,
        value=value_pred
    )
    tree, value_for_backup = expand_node(tree, expansion_data)

    # --- 3. Backup ---
    backup_path_nodes = path_nodes.at[selection_path_length].set(leaf_node_idx)
    backup_path_actions = path_actions.at[selection_path_length].set(action_to_expand)
    backup_path_length = selection_path_length + 1

    backup_request = PathData(
        path_nodes=backup_path_nodes,
        path_actions=backup_path_actions,
        path_length=backup_path_length,
        value_to_backup=value_for_backup
    )
    tree = backup(tree, backup_request, step_config.backup_config)

    # --- Prepare state for next loop iteration ---
    next_loop_state = SimulationLoopState(tree=tree, network_variables=updated_network_variables) # <<< UPDATED construction >>>
    #jax.debug.print("3. Visit at end: {}", tree.children_visits[ROOT_INDEX])

    return (next_loop_state, key)

@partial( # Keep JIT enabled!
    jax.jit,
    static_argnames=(
        "network_apply_initial_fn",
        "network_apply_recurrent_fn",
        "hidden_size",
        "num_actions",
        "max_nodes"
    )
)

def run_mcts(
    mcts_input: MCTSInput,
    key: chex.PRNGKey,
    network_apply_initial_fn: NetworkApplyFn,
    network_apply_recurrent_fn: NetworkApplyFn,
    hidden_size: int,
    num_actions: int,
    max_nodes: int,
) -> tuple[chex.Array, TreeData, chex.ArrayTree]:
    """Runs MCTS search using Flax networks."""
    # Extract initial network variables
    initial_network_variables = mcts_input.initial_network_variables # <<< UPDATED access >>>
    root_observation = mcts_input.root_observation
    root_valid_mask = mcts_input.root_valid_mask.astype(jnp.bool_)
    mcts_config = mcts_input.mcts_config

    key, init_key, noise_key, loop_key = jax.random.split(key, 4)

    # --- 1. Initial Inference ---
    rngs_init_dict = {'dropout': init_key}
    network_output_init, updated_network_variables_after_init = network_apply_initial_fn(
        initial_network_variables, root_observation, rngs=rngs_init_dict
    )
    hidden_state_root = network_output_init.hidden_state
    policy_logits_root = network_output_init.policy_logits
    value_root = network_output_init.value.astype(FDT)

    root_data = RootData(
        hidden_state=hidden_state_root,
        policy_logits=policy_logits_root,
        value=value_root,
        valid_actions_mask=root_valid_mask
    )

    # --- 2. Tree Init ---
    temp_tree_structure = TreeStructureConfig(
        hidden_size=hidden_size, max_nodes=max_nodes, num_actions=num_actions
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

    # Initialize loop state with network variables *after* initial inference
    loop_init_carry = (
        SimulationLoopState(tree=tree, network_variables=updated_network_variables_after_init), # <<< UPDATED construction >>>
        loop_key
    )

    # Run the simulation loop
    final_loop_carry = jax.lax.fori_loop(
        0, mcts_config.num_simulations, sim_step_partial, loop_init_carry
    )

    # --- Extract final state ---
    final_loop_state, _ = final_loop_carry
    final_tree = final_loop_state.tree
    final_network_variables = final_loop_state.network_variables # <<< UPDATED access >>>

    # --- 4. Calculate Policy ---
    root_visits = final_tree.children_visits[ROOT_INDEX]
    total_root_visits = jnp.sum(root_visits)
    policy_probs = jnp.where(
        root_valid_mask,
        root_visits.astype(FDT) / jnp.maximum(total_root_visits.astype(FDT), 1.0),
        0.0
    )
    policy_probs = policy_probs / jnp.maximum(jnp.sum(policy_probs), jnp.finfo(FDT).tiny)

    return policy_probs, final_tree, final_network_variables