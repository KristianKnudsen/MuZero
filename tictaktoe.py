import jax
import jax.numpy as jnp
from typing import Tuple, List, Any

class TicTacToe:
    @staticmethod
    def generate_state():
        """Create an initial game state with player 1's turn and an empty board."""
        turn = 1
        board = jnp.zeros((3, 3), dtype=jnp.int32)
        return [turn, board]
    
    @staticmethod
    def get_legal_moves(state) -> List[Tuple[int, int]]:
        """Get legal moves as list of tuples. Not JIT-compatible but useful for debugging."""
        board = state[1]
        # Convert to numpy for processing
        board_np = jnp.asarray(board)
        legal_moves_array = jnp.argwhere(board_np == 0)
        # Convert to Python list of tuples for easier handling
        legal_moves = [(int(move[0]), int(move[1])) for move in legal_moves_array]
        return legal_moves
    
    @staticmethod
    def get_action_mask(state) -> jnp.ndarray:
        """Get a flattened action mask where 1 indicates a legal move."""
        board = state[1]
        # Create a mask where empty cells (0) become valid moves (1) and occupied cells become invalid (0)
        mask = (board == 0).astype(jnp.int32)
        # Flatten to a 9-element array
        return mask.flatten()
    
    @staticmethod
    def action_idx_to_position(action_idx: int) -> Tuple[int, int]:
        """Convert a flat action index (0-8) to a board position (row, col)."""
        row = action_idx // 3
        col = action_idx % 3
        return (row, col)
    
    @staticmethod
    def action_mask_to_indices(action_mask: jnp.ndarray) -> jnp.ndarray:
        """Convert an action mask to array of valid action indices. JIT-compatible."""
        all_indices = jnp.arange(9)
        # Only select the ones where the mask is 1
        # This avoids the nonzero operation completely
        return all_indices[action_mask == 1]
    
    @staticmethod
    @jax.jit
    def make_move(state, action_idx: int):
        """Make a move on the board using a flattened action index."""
        turn, board = state
        
        # Convert action index to 2D position
        row = action_idx // 3
        col = action_idx % 3
        
        # Create updated board (immutably)
        updated_board = board.at[row, col].set(turn)
        
        # Switch turns
        new_turn = -turn
        
        return [new_turn, updated_board]
    
    @staticmethod
    @jax.jit
    def check_game_state(state):
        """
        Check if the game is over and determine the winner.
        Returns (is_terminal, reward)
        """
        _, board = state
        
        # Check rows
        row_sums = jnp.sum(board, axis=1)
        player1_row_win = jnp.any(row_sums == 3)
        player2_row_win = jnp.any(row_sums == -3)
        
        # Check columns
        col_sums = jnp.sum(board, axis=0)
        player1_col_win = jnp.any(col_sums == 3)
        player2_col_win = jnp.any(col_sums == -3)
        
        # Check diagonals
        diag_sum = jnp.sum(jnp.diag(board))
        anti_diag_sum = jnp.sum(jnp.diag(jnp.fliplr(board)))
        
        player1_diag_win = (diag_sum == 3) | (anti_diag_sum == 3)
        player2_diag_win = (diag_sum == -3) | (anti_diag_sum == -3)
        
        # Check if player 1 wins
        player1_wins = player1_row_win | player1_col_win | player1_diag_win
        
        # Check if player 2 wins
        player2_wins = player2_row_win | player2_col_win | player2_diag_win
        
        # Check for draw (all positions filled)
        is_draw = jnp.all(board != 0)
        
        # Determine game state and reward
        is_terminal = player1_wins | player2_wins | is_draw
        
        # Calculate reward
        reward = jnp.where(player1_wins, 1, 
                  jnp.where(player2_wins, -1, 
                  jnp.where(is_draw, 0, 0)))
        
        return is_terminal, reward
    

    @staticmethod
    def print_board(state):
        """Print the board in a human-readable format."""
        _, board = state
        board_np = jnp.asarray(board)
        
        print("  0 1 2")
        print(" -------")
        for i in range(3):
            row = []
            for j in range(3):
                if board_np[i, j] == 1:
                    row.append("X")
                elif board_np[i, j] == -1:
                    row.append("O")
                else:
                    row.append(" ")
            print(f"{i}| {row[0]} {row[1]} {row[2]} |")
        print(" -------")