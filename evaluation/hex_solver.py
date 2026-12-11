"""Exact minimax for small Hex boards under the repository rules."""

from functools import lru_cache


class HexSolver:
    def __init__(self, size=4):
        if not 1 <= size <= 4:
            raise ValueError("Exact solver supports boards of size 1 through 4")
        self.size = size
        self.full = (1 << (size * size)) - 1
        self.starts = (2**size - 1, sum(1 << (r * size) for r in range(size)))
        self.ends = (self.starts[0] << (size * (size - 1)),
                     self.starts[1] << (size - 1))
        self.neighbors = []
        for cell in range(size * size):
            row, col = divmod(cell, size)
            self.neighbors.append(sum(
                1 << (r * size + c)
                for r, c in ((row-1,col), (row-1,col+1), (row,col-1),
                             (row,col+1), (row+1,col-1), (row+1,col))
                if 0 <= r < size and 0 <= c < size
            ))
        self.connected = lru_cache(maxsize=None)(self._connected)
        self.value = lru_cache(maxsize=1_000_000)(self._value)

    @staticmethod
    def masks(board):
        masks = [0, 0]
        for cell, piece in enumerate(board.flat):
            if piece:
                masks[int(piece) - 1] |= 1 << cell
        return tuple(masks)

    def _connected(self, stones, player):
        if not stones & self.ends[player]:
            return False
        frontier = stones & self.starts[player]
        remaining = stones ^ frontier
        while frontier:
            bit = frontier & -frontier
            if bit & self.ends[player]:
                return True
            discovered = self.neighbors[bit.bit_length() - 1] & remaining
            remaining ^= discovered
            frontier = (frontier ^ bit) | discovered
        return False

    def _value(self, x, o, turn):
        if self.connected((x, o)[1 - turn], 1 - turn):
            return -1
        empty = self.full ^ (x | o)
        while empty:
            move = empty & -empty
            empty ^= move
            if self._after(x, o, turn, move) == 1:
                return 1
        return -1

    def _after(self, x, o, turn, move):
        if turn == 0:
            return -self.value(x | move, o, 1)
        return -self.value(x, o | move, 0)

    def action_values(self, state):
        if state.board_size != self.size:
            raise ValueError("State size does not match solver")
        if state.is_terminal():
            return {}
        x, o = self.masks(state.board)
        return {a: self._after(x, o, state.current_player, 1 << a)
                for a in state.get_legal_actions()}
