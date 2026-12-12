from functools import lru_cache
import unittest

import numpy as np

from evaluation.hex_solver import HexSolver
from hex.game import HexState
from probzero.node import SearchNode
from probzero.search import route_particles


class HexSolverTests(unittest.TestCase):
    def test_matches_game_recursion(self):
        solver = HexSolver(3)

        @lru_cache(None)
        def brute(board, turn):
            state = HexState(3, board=np.frombuffer(board, dtype=np.int8).reshape(3, 3),
                             current_player=turn, move_count=sum(x != 0 for x in board))
            if state.is_terminal():
                return state.get_outcome()
            return max(-brute(state.apply(a).board.astype(np.int8).tobytes(), 1 - turn)
                       for a in state.get_legal_actions())

        for opening in range(9):
            state = HexState(3).apply(opening)
            self.assertEqual(solver.action_values(state), {
                a: -brute(state.apply(a).board.astype(np.int8).tobytes(), 0)
                for a in state.get_legal_actions()
            })

    def test_terminal_revisits_count_without_redirecting_particles(self):
        state = HexState(3)
        for action in (0, 1, 3, 2):
            state = state.apply(action)
        root = SearchNode(state)
        root.is_instantiated = True
        root.prior = np.zeros(9)
        root.prior[6] = 1.0
        root.children[6] = SearchNode(state.apply(6))
        root.children[6].is_instantiated = True
        self.assertTrue(root.children[6].is_terminal)
        counts = {}
        root.children[6].visits = 1
        self.assertEqual(route_particles(root, 8, {}, [], edge_counts=counts), 8)
        self.assertEqual(root.children[6].visits, 9)
        self.assertEqual(root.visits, 8)
        self.assertEqual(root.explored_actions, [6])
        self.assertEqual(root.get_search_policy()[6], 1.0)
        self.assertEqual(counts, {(root.state.hash(), 6): 8})
        root.children[7] = SearchNode(state.apply(7))
        queue = []
        self.assertEqual(route_particles(root, 8, {}, queue, edge_counts=counts), 8)
        self.assertEqual(queue, [])
        self.assertEqual(root.children[6].visits, 17)
        self.assertEqual(root.visits, 16)
        self.assertEqual(counts, {(root.state.hash(), 6): 16})
