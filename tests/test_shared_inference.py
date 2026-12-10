"""Shared inference must preserve each game's search and targets."""

from dataclasses import replace
import unittest

import numpy as np
import torch

from config import Config
from hex.game import HexState
from probzero.node import SearchNode
from probzero.search import backpropagate_search, safe_arctanh
from training.self_play import shared_self_play


class CountingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.batches = []

    def forward(self, states):
        self.batches.append(len(states))
        # Fixed, board-dependent outputs avoid roundoff from changing convolution sizes.
        stones = states[:, 0].flatten(1) - states[:, 1].flatten(1)
        logits = stones.roll(1, dims=1) / 4
        value = stones[:, :3].sum(dim=1, keepdim=True) / 8
        outcome = stones[:, -3:].sum(dim=1, keepdim=True) / 4
        return logits, value, outcome


class SharedInferenceTest(unittest.TestCase):
    def test_fully_explored_node_has_no_residual_bootstrap_mass(self):
        root = SearchNode(HexState(2))
        root.is_instantiated = True
        root.prior = np.full(4, 0.24999994, dtype=np.float32)
        root.v_net = root.z_net = -2.0
        for move in root.legal_actions:
            child = SearchNode(root.state.apply(move))
            child.is_instantiated = True
            child.v = child.v_target = -10.0
            root.children[move] = child
        backpropagate_search(root)
        self.assertAlmostEqual(root.v, safe_arctanh(1.0))
        self.assertAlmostEqual(root.v_target, safe_arctanh(1.0))
        self.assertAlmostEqual(float(root.prior.sum()), 1.0)

    def test_game_targets_and_order_survive_uneven_groups(self):
        config = Config(board_size=3, num_particles=5, num_batches=3, seed=932,
                        games_per_cycle=5, inference_games=1, device="cpu",
                        outcome_value_bootstrap=True, explored_policy_targets=True)
        serial = CountingModel()
        reference = list(shared_self_play(serial, config, cycle=2))
        self.assertEqual(len(reference), 5)
        for width in (3, 8):
            with self.subTest(width=width):
                model = CountingModel()
                result = list(shared_self_play(model, replace(config, inference_games=width), cycle=2))
                self.assertEqual(sum(model.batches), sum(serial.batches))
                self.assertLess(len(model.batches), len(serial.batches))
                self.assertGreater(max(model.batches), max(serial.batches))
                self.assertEqual(list(map(len, result)), list(map(len, reference)))
                for actual, expected in zip(result, reference):
                    self.assertTrue(actual)
                    for row, original in zip(actual, expected):
                        for field in row._fields:
                            np.testing.assert_array_equal(getattr(row, field), getattr(original, field))
