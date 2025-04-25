# --- START OF FILE tic_tac_toe_env.py ---

import jax
import jax.numpy as jnp
import chex
from functools import partial
from config import IDT, FDT # Assuming these are jnp.int32, jnp.float32

# --- Constants ---
BOARD_SIZE = 3
NUM_ACTIONS = BOARD_SIZE * BOARD_SIZE # 9 actions (0-8)
OBS_DIM = BOARD_SIZE * BOARD_SIZE + 1 # 9 board cells + 1 player indicator
MAX_STEPS_IN_GAME = NUM_ACTIONS # Game ends latest when board is full

PLAYER_X = jnp.array(1, dtype=IDT)
PLAYER_O = jnp.array(-1, dtype=IDT)
EMPTY_CELL = jnp.array(0, dtype=IDT)
NO_WINNER = jnp.array(0, dtype=IDT) # Use 0 for draw/ongoing winner status initially

# --- State ---
@chex.dataclass(frozen=True)
class TTTState:
    """State of the Tic-Tac-Toe game."""
    board: chex.Array # Shape (BOARD_SIZE, BOARD_SIZE), dtype=IDT (0=empty, 1=X, -1=O)
    current_player: chex.Array # Shape (), dtype=IDT (1=X, -1=O)
    done: chex.Array       # Shape (), dtype=jnp.bool_
    winner: chex.Array     # Shape (), dtype=IDT (1=X won, -1=O won, 0=draw/ongoing)
    steps: chex.Array      # Shape (), dtype=IDT (Number of moves made)

# --- Environment Functions ---

@partial(jax.jit, static_argnames=())
def reset(key: chex.PRNGKey) -> tuple[TTTState, chex.Array]:
    """Resets the environment to the initial state."""
    # Key is not used in TTT reset, but kept for API consistency
    del key

    initial_board = jnp.full((BOARD_SIZE, BOARD_SIZE), EMPTY_CELL, dtype=IDT)
    initial_state = TTTState(
        board=initial_board,
        current_player=PLAYER_X, # X always starts
        done=jnp.array(False),
        winner=NO_WINNER,
        steps=jnp.array(0, dtype=IDT)
    )
    initial_observation = _get_observation(initial_state)
    return initial_state, initial_observation

@partial(jax.jit, static_argnames=())
def get_valid_mask(state: TTTState) -> chex.Array:
    """Returns a boolean mask of valid actions (empty cells)."""
    # Flatten the board and check for empty cells
    valid_actions = (state.board.flatten() == EMPTY_CELL)
    # Ensure the mask is boolean
    return valid_actions.astype(jnp.bool_)

@partial(jax.jit, static_argnames=())
def step(key: chex.PRNGKey, state: TTTState, action: IDT) -> tuple[TTTState, chex.Array, FDT, jnp.bool_, dict]:
    """Steps the environment."""
    # Key is not used in TTT step, but kept for API consistency
    del key

    # --- Internal helper to handle game termination ---
    def _terminate(current_state: TTTState, winning_player: IDT, is_draw: jnp.bool_) -> tuple[TTTState, chex.Array, FDT]:
        final_state = current_state.replace(
            done=jnp.array(True),
            # Winner is the player who just won, or 0 if draw
            winner=jnp.where(is_draw, NO_WINNER, winning_player)
        )
        final_observation = _get_observation(final_state)
        # Reward is 1.0 if the current_player won, -1.0 if the other player won (on prev turn), 0.0 if draw
        # Since winning_player is the one who achieved the win state:
        win_reward_value = 1.0
        draw_reward_value = 0.0
        reward = jnp.where(is_draw, draw_reward_value, win_reward_value).astype(FDT)
        return final_state, final_observation, reward

    # --- Check if game is already done ---
    # If already done, return current state, 0 reward, done=True
    is_already_done = state.done
    # We need placeholder values for the 'not done' branch calculations
    placeholder_state = state
    placeholder_obs = _get_observation(state)
    placeholder_reward = jnp.array(0.0, dtype=FDT)

    def perform_step(current_state: TTTState, current_action: IDT):
        # --- Action Validity (checked implicitly by MCTS using get_valid_mask, but good practice) ---
        row, col = jnp.divmod(current_action, BOARD_SIZE)
        is_valid_move = (current_state.board[row, col] == EMPTY_CELL)

        # --- Update board (assuming valid move from MCTS) ---
        # If MCTS could potentially give an invalid move, add error handling or masking here.
        # For now, we assume MCTS respects the mask.
        next_board = current_state.board.at[row, col].set(current_state.current_player)
        next_steps = current_state.steps + 1

        # --- Check for win ---
        player_won = _check_win(next_board, current_state.current_player)

        # --- Check for draw ---
        # Draw if no one won AND the board is full (or max steps reached)
        is_full = (next_steps == MAX_STEPS_IN_GAME)
        is_draw = ~player_won & is_full

        # --- Check if game ended this step ---
        game_just_ended = player_won | is_draw

        # --- Terminate if needed ---
        terminated_state, terminated_obs, terminated_reward = _terminate(
            current_state.replace(board=next_board, steps=next_steps), # Pass updated board/steps
            current_state.current_player, # The player who just moved is the potential winner
            is_draw
        )

        # --- Continue if not ended ---
        continued_state = current_state.replace(
            board=next_board,
            current_player=-current_state.current_player, # Switch player
            done=jnp.array(False),
            winner=NO_WINNER,
            steps=next_steps
        )
        continued_obs = _get_observation(continued_state)
        continued_reward = jnp.array(0.0, dtype=FDT) # No reward for ongoing steps

        # --- Select output based on whether the game just ended ---
        final_state = jax.lax.cond(game_just_ended, lambda: terminated_state, lambda: continued_state)
        final_obs = jax.lax.cond(game_just_ended, lambda: terminated_obs, lambda: continued_obs)
        final_reward = jax.lax.cond(game_just_ended, lambda: terminated_reward, lambda: continued_reward)
        final_done = game_just_ended # Done flag is simply whether the game ended

        return final_state, final_obs, final_reward, final_done

    # --- Main step logic ---
    # Use lax.cond to avoid executing step logic if already done
    final_state, final_obs, final_reward, final_done = jax.lax.cond(
        is_already_done,
        lambda: (placeholder_state, placeholder_obs, placeholder_reward, is_already_done),
        lambda: perform_step(state, action)
    )

    # Return consistent tuple format
    return final_state, final_obs, final_reward, final_done, {} # Empty info dict

# --- Internal Helper Functions ---

@partial(jax.jit, static_argnames=())
def _get_observation(state: TTTState) -> chex.Array:
    """Creates the observation array from the state."""
    flat_board = state.board.flatten().astype(FDT) # Convert board to float for NN
    player_indicator = jnp.array([state.current_player.astype(FDT)]) # Player as float
    # Concatenate board and player indicator
    observation = jnp.concatenate([flat_board, player_indicator], axis=0)
    chex.assert_shape(observation, (OBS_DIM,))
    return observation

@partial(jax.jit, static_argnames=())
def _check_win(board: chex.Array, player: IDT) -> jnp.bool_:
    """Checks if the given player has won on the board."""
    target_sum = player * BOARD_SIZE

    # Check rows and columns
    row_win = jnp.any(jnp.sum(board, axis=1) == target_sum)
    col_win = jnp.any(jnp.sum(board, axis=0) == target_sum)

    # Check diagonals
    diag1_win = (jnp.trace(board) == target_sum)
    diag2_win = (jnp.trace(jnp.fliplr(board)) == target_sum)

    return row_win | col_win | diag1_win | diag2_win