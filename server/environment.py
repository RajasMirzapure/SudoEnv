import uuid
from typing import List
import copy
from openenv.core.env_server import Environment

# Support both in-repo and standalone imports
try:
    # In-repo imports (when running from OpenEnv repository)
    from ..models import SudoObservation, SudoAction, SudoState
except ImportError as e:
    if "relative import" not in str(e) and "no known parent package" not in str(e):
        raise
    # Standalone imports (when running via uvicorn server.app:app)
    from models import SudoObservation, SudoAction, SudoState

class SudoEnvironment(Environment):
    ROWS=9
    COLUMNS=9
    def __init__(self, dataset=None):
        super().__init__()
        self.dataset = dataset
        self._current_puzzle = None
        self.puzzle_solved = False
        self.illegal_move_count = 0
        self.reset()

    def reset(self, task_config: dict = None, **kwargs) -> SudoObservation:
        difficulty = task_config.get("difficulty", "easy") if task_config else "easy"
        if self.puzzle_solved or self._current_puzzle is None:
            self._current_puzzle = self._get_new_puzzle_from_dataset(difficulty)
            self.puzzle_solved = False

        self.board = copy.deepcopy(self._current_puzzle)

        self.step_count = 0
        self.illegal_move_count = 0
        self.invalid_move_played = False
        
        self._state = SudoState(
            board=copy.deepcopy(self.board),
            initial_board=copy.deepcopy(self._current_puzzle),
            episode_id=str(uuid.uuid4()),
            step_count=self.step_count,
        )
        return self.observ()
     

    def step(self, action: SudoAction) -> SudoObservation:
        # Unpack the action
        row = action.row
        col = action.column
        value = action.value
        
        self.step_count += 1
        reward = 0.05
        done = False

        # --- VALIDATION ---
        # A move is illegal if it overwrites a starting clue OR breaks Sudoku math rules
        is_starting_clue = self._current_puzzle[row][col] != 0
        breaks_rules = not self._is_valid_sudoku_move(row, col, value)

        if is_starting_clue or breaks_rules:
            # Illegal Move! Give a strike.
            self.illegal_move_count += 1
            reward = 0.01  # Punishment (normalized to 0.01)

            # Check 3-Strike Rule
            if self.illegal_move_count >= 3:
                done = True
        else:
            # --- LEGAL MOVE ---
            # Reset strikes back to 0
            self.illegal_move_count = 0  
            
            # Place the number on the board
            self.board[row][col] = value
            reward = 0.1  # Small positive reward for making a valid move

            # Check if this move just finished the game
            if self.isDone():
                self.puzzle_solved = True
                done = True
                reward = 0.99  # Big reward for winning (normalized to 0.99)

        # --- MAX STEPS CHECK ---
        if self.step_count >= 200:
            done = True

        # --- UPDATE STATE ---
        self._state.board = copy.deepcopy(self.board)
        self._state.step_count = self.step_count

        return self.observ(reward, done)
    

    def observ(self, reward=0.05, done=False):
        """
        Takes a snapshot of the current game to send back to the agent.
        """
        # Figure out which cells are still empty (legal places to play)
        empty_cells = []
        for r in range(self.ROWS):
            for c in range(self.COLUMNS):
                if self.board[r][c] == 0:
                    empty_cells.append((r, c)) # Returns a list of (row, col) tuples

        return SudoObservation(
            board=copy.deepcopy(self.board),
            legal_actions=empty_cells,
            reward=reward,
            done=done
        )


    def isDone(self) -> bool:
        """
        Checks if the puzzle is completely filled out.
        """
        for r in range(self.ROWS):
            for c in range(self.COLUMNS):
                if self.board[r][c] == 0:
                    return False # Found an empty space, game is not done
                    
        return True # No empty spaces found, puzzle is solved!
    
    def _is_valid_sudoku_move(self, row: int, col: int, value: int) -> bool:
        """
        Checks if placing 'value' at 'board[row][col]' follows Sudoku rules.
        """
        # 1. Check Row
        if value in self.board[row]:
            return False
            
        # 2. Check Column
        for r in range(self.ROWS):
            if self.board[r][col] == value:
                return False
                
        # 3. Check 3x3 Box
        start_row = (row // 3) * 3
        start_col = (col // 3) * 3
        for r in range(start_row, start_row + 3):
            for c in range(start_col, start_col + 3):
                if self.board[r][c] == value:
                    return False
                    
        return True

    def _get_new_puzzle_from_dataset(self, difficulty="easy"):
        """
        Placeholder for fetching a new Sudoku puzzle based on difficulty.
        Returns a 9x9 list of lists (0 for empty cells).
        """
        easy = [
            [5, 3, 0, 0, 7, 0, 0, 0, 0],
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9]
        ]
        medium = [
            [0, 0, 0, 2, 6, 0, 7, 0, 1],
            [6, 8, 0, 0, 7, 0, 0, 9, 0],
            [1, 9, 0, 0, 0, 4, 5, 0, 0],
            [8, 2, 0, 1, 0, 0, 0, 4, 0],
            [0, 0, 4, 6, 0, 2, 9, 0, 0],
            [0, 5, 0, 0, 0, 3, 0, 2, 8],
            [0, 0, 9, 3, 0, 0, 0, 7, 4],
            [0, 4, 0, 0, 5, 0, 0, 3, 6],
            [7, 0, 3, 0, 1, 8, 0, 0, 0]
        ]
        hard = [
            [0, 2, 0, 6, 0, 8, 0, 0, 0],
            [5, 8, 0, 0, 0, 9, 7, 0, 0],
            [0, 0, 0, 0, 4, 0, 0, 0, 0],
            [3, 7, 0, 0, 0, 0, 5, 0, 0],
            [6, 0, 0, 0, 0, 0, 0, 0, 4],
            [0, 0, 8, 0, 0, 0, 0, 1, 3],
            [0, 0, 0, 0, 2, 0, 0, 0, 0],
            [0, 0, 9, 8, 0, 0, 0, 3, 6],
            [0, 0, 0, 3, 0, 6, 0, 9, 0]
        ]
        if difficulty == "medium":
            return copy.deepcopy(medium)
        elif difficulty == "hard":
            return copy.deepcopy(hard)
        return copy.deepcopy(easy)

    @property
    def state(self) -> SudoState:
        return self._state