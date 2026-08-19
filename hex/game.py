"""
Hex game environment implementing the ProbZero Environment Contract.

Provides:
- HexState: immutable game state with hash, encode, is_terminal, get_outcome
- HexGame: factory/utility wrapper

Player 1 (index 0) connects TOP ↔ BOTTOM.
Player 2 (index 1) connects LEFT ↔ RIGHT.
Hex has no draws by design.
"""

import numpy as np
from typing import List, Optional, Tuple
import copy
import random


# ── Zobrist Hashing ──────────────────────────────────────────────────────────

class ZobristTable:
    """Pre-computed random bitstrings for Zobrist hashing."""

    _tables = {}  # Cache per board_size

    @classmethod
    def get(cls, board_size: int) -> np.ndarray:
        """
        Returns table of shape (2, board_size, board_size) with random 64-bit ints.
        Table[player][row][col] gives the bitstring for that placement.
        """
        if board_size not in cls._tables:
            rng = random.Random(42 + board_size)  # Deterministic per size
            table = np.zeros((2, board_size, board_size), dtype=np.uint64)
            for p in range(2):
                for r in range(board_size):
                    for c in range(board_size):
                        table[p, r, c] = rng.getrandbits(64)
            cls._tables[board_size] = table
        return cls._tables[board_size]


# ── Union-Find for Win Detection ─────────────────────────────────────────────

class UnionFind:
    """Disjoint-set with path compression and union by rank."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # Path halving
            x = self.parent[x]
        return x

    def union(self, x: int, y: int):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1

    def connected(self, x: int, y: int) -> bool:
        return self.find(x) == self.find(y)


# ── Hex Game State ───────────────────────────────────────────────────────────

class HexState:
    """
    Immutable game state for NxN Hex.

    Board encoding:
        0 = empty, 1 = player 0's stone, 2 = player 1's stone.

    Implements the Environment Contract (Section S1):
        - hash() → int (Zobrist)
        - encode() → ndarray [2, N, N]
        - is_terminal() → bool
        - get_outcome() → {-1, +1}
    """

    # Hex neighbors: 6-connectivity on the hex grid
    _DIRECTIONS = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]

    def __init__(self, board_size: int, board: Optional[np.ndarray] = None,
                 current_player: int = 0, zobrist_hash: Optional[int] = None,
                 move_count: int = 0):
        self.board_size = board_size
        self.board = board if board is not None else np.zeros(
            (board_size, board_size), dtype=np.int8
        )
        self.current_player = current_player  # 0 or 1
        self.move_count = move_count

        # Zobrist hash
        self._zobrist_table = ZobristTable.get(board_size)
        if zobrist_hash is not None:
            self._hash = zobrist_hash
        else:
            self._hash = self._compute_full_hash()

        # Cache terminal check
        self._terminal: Optional[bool] = None
        self._winner: Optional[int] = None  # 0 or 1

    def _compute_full_hash(self) -> int:
        """Compute Zobrist hash from scratch."""
        h = 0
        for r in range(self.board_size):
            for c in range(self.board_size):
                piece = self.board[r, c]
                if piece != 0:
                    h ^= int(self._zobrist_table[piece - 1, r, c])
        return h

    def hash(self) -> int:
        """Unique integer hash for transposition table lookups."""
        # Include current player in hash to distinguish same board positions
        # with different players to move
        return self._hash ^ (self.current_player * 0xDEADBEEF_CAFEBABE)

    def encode(self) -> np.ndarray:
        """
        Encode board as tensor [2, N, N].
        Plane 0: current player's stones (1.0 where stone present)
        Plane 1: opponent's stones (1.0 where stone present)
        """
        current_piece = self.current_player + 1  # 1 or 2
        opponent_piece = 2 - self.current_player  # 2 or 1

        planes = np.zeros((2, self.board_size, self.board_size), dtype=np.float32)
        planes[0] = (self.board == current_piece).astype(np.float32)
        planes[1] = (self.board == opponent_piece).astype(np.float32)
        return planes

    def get_legal_actions(self) -> List[int]:
        """Return list of legal actions (flattened cell indices of empty cells)."""
        flat = self.board.flatten()
        return [i for i in range(len(flat)) if flat[i] == 0]

    def apply(self, action: int) -> 'HexState':
        """
        Apply action and return a new HexState with swapped player.
        Action is a flattened index [0, N*N).
        """
        r, c = divmod(action, self.board_size)

        assert self.board[r, c] == 0, (
            f"Illegal move: cell ({r},{c}) is occupied "
            f"(board value={self.board[r, c]})"
        )

        new_board = self.board.copy()
        piece = self.current_player + 1  # 1 or 2
        new_board[r, c] = piece

        # Incrementally update Zobrist hash
        new_hash = self._hash ^ int(self._zobrist_table[self.current_player, r, c])
        next_player = 1 - self.current_player

        return HexState(
            board_size=self.board_size,
            board=new_board,
            current_player=next_player,
            zobrist_hash=new_hash,
            move_count=self.move_count + 1,
        )

    def _neighbors(self, r: int, c: int) -> List[Tuple[int, int]]:
        """Return valid neighbor coordinates for cell (r, c)."""
        result = []
        for dr, dc in self._DIRECTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.board_size and 0 <= nc < self.board_size:
                result.append((nr, nc))
        return result

    def _check_winner(self, player: int) -> bool:
        """
        Check if `player` has won using Union-Find.
        Player 0: connect top (row 0) to bottom (row N-1).
        Player 1: connect left (col 0) to right (col N-1).
        """
        n = self.board_size
        piece = player + 1  # 1 or 2

        # Virtual nodes: top/left = n*n, bottom/right = n*n+1
        uf = UnionFind(n * n + 2)
        virtual_start = n * n
        virtual_end = n * n + 1

        for r in range(n):
            for c in range(n):
                if self.board[r, c] != piece:
                    continue

                idx = r * n + c

                # Connect to virtual start/end
                if player == 0:  # Top-bottom
                    if r == 0:
                        uf.union(idx, virtual_start)
                    if r == n - 1:
                        uf.union(idx, virtual_end)
                else:  # Left-right
                    if c == 0:
                        uf.union(idx, virtual_start)
                    if c == n - 1:
                        uf.union(idx, virtual_end)

                # Connect to same-color neighbors
                for nr, nc in self._neighbors(r, c):
                    if self.board[nr, nc] == piece:
                        uf.union(idx, nr * n + nc)

        return uf.connected(virtual_start, virtual_end)

    def is_terminal(self) -> bool:
        """Check if the game is over (someone has won)."""
        if self._terminal is not None:
            return self._terminal

        # Only the player who just moved could have won
        last_player = 1 - self.current_player
        if self.move_count > 0 and self._check_winner(last_player):
            self._terminal = True
            self._winner = last_player
        elif self.move_count == self.board_size * self.board_size:
            # Board is full — Hex can't draw, but defensively handle it
            # In theory this can't happen without someone winning first
            self._terminal = True
            self._winner = None
        else:
            self._terminal = False

        return self._terminal

    def get_outcome(self) -> int:
        """
        Get outcome RELATIVE TO THE CURRENT PLAYER.
        Returns +1 if current player wins, -1 if opponent wins.
        Must only be called on terminal states.
        """
        assert self.is_terminal(), "get_outcome called on non-terminal state"

        if self._winner is None:
            return 0  # Shouldn't happen in Hex

        if self._winner == self.current_player:
            return 1
        else:
            return -1

    def __repr__(self) -> str:
        symbols = {0: '.', 1: 'X', 2: 'O'}
        lines = []
        for r in range(self.board_size):
            indent = ' ' * r
            row_str = ' '.join(symbols[self.board[r, c]]
                               for c in range(self.board_size))
            lines.append(indent + row_str)

        player_name = 'X' if self.current_player == 0 else 'O'
        lines.append(f"\nPlayer to move: {player_name} "
                     f"(connects {'top-bottom' if self.current_player == 0 else 'left-right'})")
        return '\n'.join(lines)


# ── Hex Game Factory ─────────────────────────────────────────────────────────

class HexGame:
    """Utility wrapper for creating Hex games."""

    def __init__(self, board_size: int):
        self.board_size = board_size

    def initial_state(self) -> HexState:
        """Create and return the initial (empty) game state."""
        return HexState(self.board_size)

    @property
    def action_size(self) -> int:
        return self.board_size * self.board_size
