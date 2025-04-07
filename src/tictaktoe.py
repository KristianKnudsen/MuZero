import jax
import jax.numpy as jnp

#@jax.jit
def generate_state() -> jnp.ndarray:
    """
    Create an initial game state as a 1D array of shape (10,):
        state[0]   = current turn (+1 or -1)
        state[1:]  = flattened board (9 cells)
    """
    turn = jnp.array([1], dtype=jnp.int32)              # +1 => player 1
    board = jnp.zeros((9,), dtype=jnp.int32)            # empty board
    return jnp.concatenate([turn, board])               # shape (10,)

#@jax.jit
def get_action_mask(state: jnp.ndarray) -> jnp.ndarray:
    """
    Return a mask of shape (9,) where 1 => legal move, 0 => illegal.
    A move is legal if the corresponding board cell == 0.
    """
    board_flat = state[1:]                 # shape (9,)
    return (board_flat == 0).astype(jnp.int32)

#@jax.jit
def action_mask_to_indices(action_mask: jnp.ndarray) -> jnp.ndarray:
    """
    Convert an action mask (shape (9,)) into the valid action indices.
    Returns a 1D array of shape (N,) containing the legal move indices.
    """
    # jnp.where(condition) returns a tuple (indices,) 
    # so we take [0] to get the array of indices.
    return jnp.where(action_mask == 1)[0]

#jax.jit
def make_move(state: jnp.ndarray, action_idx: int) -> jnp.ndarray:
    """
    Place the current player's marker at 'action_idx' (0..8) if legal.
    Returns updated state; if move is illegal, returns the original state.
    """
    turn = state[0]
    board_flat = state[1:]  # shape (9,)

    # Check if selected cell is empty (i.e., 0)
    is_legal = board_flat[action_idx] == 0

    # If legal, update the board and flip turn
    new_board_flat = board_flat.at[action_idx].set(turn)
    new_turn = -turn
    new_state = jnp.concatenate([jnp.array([new_turn], dtype=jnp.int32), new_board_flat])

    # If illegal, return original state
    return jax.lax.select(is_legal, new_state, state)


#@jax.jit
def check_game_state(state: jnp.ndarray) -> tuple:
    """
    Check if the game is over (win or draw) and return:
        (is_terminal, reward)
    where reward = +1 if Player 1 wins, -1 if Player 2 wins, else 0.
    """
    board_flat = state[1:]             # shape (9,)
    board_2d = board_flat.reshape((3, 3))

    # Row/column sums
    row_sums = jnp.sum(board_2d, axis=1)   # shape (3,)
    col_sums = jnp.sum(board_2d, axis=0)   # shape (3,)

    # Diagonals
    diag_sum      = jnp.sum(jnp.diag(board_2d))
    anti_diag_sum = jnp.sum(jnp.diag(jnp.fliplr(board_2d)))

    # Player 1 (X) wins if sum == +3
    p1_win = ((row_sums == 3).any() |
                (col_sums == 3).any() |
                (diag_sum == 3) |
                (anti_diag_sum == 3))

    # Player 2 (O) wins if sum == -3
    p2_win = ((row_sums == -3).any() |
                (col_sums == -3).any() |
                (diag_sum == -3) |
                (anti_diag_sum == -3))

    is_draw = jnp.all(board_flat != 0)

    is_terminal = (p1_win | p2_win | is_draw).astype(jnp.int32)
    reward = jnp.where(p1_win | p2_win, 1, 0).astype(jnp.int32)

    return is_terminal, reward

# ----------------------------------------------------------------------
# The following are *not* JIT-compatible because they have Python loops
# or side effects. They are still useful for debugging or printing.
# ----------------------------------------------------------------------
def get_legal_moves_python(state) -> list:
    """
    Pure-Python version that returns a list of legal action indices.
    (Not jitted because we produce a Python list, which is a side effect.)
    """
    mask = get_action_mask(state)
    # Convert to a 1D numpy array of valid indices
    valid_indices = jnp.where(mask == 1)[0]
    return list(map(int, valid_indices))

def print_board(state: jnp.ndarray):
    """
    Print the board in a human-readable format.
    (Cannot be jitted because printing is a side effect.)
    """
    board_flat = state[1:]
    board_2d = board_flat.reshape((3, 3))

    print("  0 1 2")
    print(" -------")
    for i in range(3):
        row_chars = []
        for j in range(3):
            val = board_2d[i, j]
            if val == 1:
                row_chars.append("X")
            elif val == -1:
                row_chars.append("O")
            else:
                row_chars.append(" ")
        print(f"{i}| {row_chars[0]} {row_chars[1]} {row_chars[2]} |")
    print(" -------")

