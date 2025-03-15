import numpy as np

class tictaktoe:
    def generate_state():
        turn = 1
        board = np.zeros((3, 3))
        return [turn, board]

    def get_legal_moves(state):
        board = state[1]
        legal_moves_array = np.argwhere(board == 0)
        # Convert each numpy array to a tuple
        legal_moves = [tuple(move) for move in legal_moves_array]
        return legal_moves
    
    def make_move(state, action):
        turn, board = state
        row, col = action
        if board[row, col] != 0:
            raise ValueError(f"Invalid move: Cell {action} is already occupied")
        
        updated_board = np.copy(board)
        updated_board[row, col] = turn
        
        new_turn = -turn
        
        return [new_turn, updated_board]
    
    def check_game_state(state):
        _, board = state
        
        for row in range(3):
            row_sum = np.sum(board[row, :])
            if row_sum == 3:
                return True, 1
            elif row_sum == -3:
                return True, -1
        
        for col in range(3):
            col_sum = np.sum(board[:, col])
            if col_sum == 3:
                return True, 1
            elif col_sum == -3:
                return True, -1
        
        diag_sum = np.sum(np.diag(board))
        if diag_sum == 3:
            return True, 1
        elif diag_sum == -3:
            return True, -1
        
        anti_diag_sum = np.sum(np.diag(np.fliplr(board)))
        if anti_diag_sum == 3:
            return True, 1
        elif anti_diag_sum == -3:
            return True, -1
        
        if np.all(board != 0):
            return True, 0
        
        return False, None