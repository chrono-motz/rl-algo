"""Shared inference must preserve each game's search and targets."""

from dataclasses import replace
import unittest

import numpy as np
import torch

from config import Config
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
