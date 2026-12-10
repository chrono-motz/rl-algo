import math
import unittest

import numpy as np
import torch

from config import Config
from hex.game import HexGame
from network.model import ProbZeroNet
from probzero.node import SearchNode
from probzero.search import backpropagate_search, search_action_weights
from training.self_play import (
    TrainingSample, _extract_samples, compute_target_outcomes, self_play_trajectory,
)
from training.trainer import ReplayBuffer, train_network


class TrainingTargetsTest(unittest.TestCase):
    def test_outcome_bootstrap_is_independent_of_search_value(self):
        state = HexGame(2).initial_state()
        root = SearchNode(state)
        child = SearchNode(state.apply(0))
        root.children[0] = child
        root.prior = np.array([0.25, 0.25, 0.25, 0.25])
        root.is_instantiated = child.is_instantiated = True
        root.visits = child.visits = 1
        root.v_net = math.atanh(0.2)
        root.z_net = math.atanh(0.4)
        child.v = math.atanh(0.6)
        child.z_net = child.v_target = math.atanh(-0.8)

        backpropagate_search(root)
        self.assertAlmostEqual(math.tanh(root.v), 0.0)
        self.assertAlmostEqual(math.tanh(root.v_target), 0.5)
        child.z_net = child.v_target = math.atanh(0.8)
        backpropagate_search(root)
        self.assertAlmostEqual(math.tanh(root.v), 0.0)
        self.assertAlmostEqual(math.tanh(root.v_target), 0.1)

        legacy, corrected = [], []
        _extract_samples(root, Config(board_size=2), legacy, set())
        config = Config(board_size=2, explored_policy_targets=True, outcome_value_bootstrap=True)
        _extract_samples(root, config, corrected, set())
        self.assertEqual(len(legacy), 2)
        self.assertEqual(len(corrected), 1)
        self.assertEqual(legacy[-1].value_logit, root.v)
        self.assertEqual(corrected[0].value_logit, root.v_target)
        np.testing.assert_array_equal(corrected[0].search_policy, [0.25, 0, 0, 0])
        np.testing.assert_array_equal(corrected[0].policy_mask, [1, 0, 0, 0])

    def test_terminal_targets_flip_perspective_and_ignore_other_children(self):
        state = HexGame(2).initial_state().apply(0).apply(1)
        root = SearchNode(state)
        terminal = SearchNode(state.apply(2))
        other = SearchNode(state.apply(3))
        root.children.update({2: terminal, 3: other})
        root.prior = np.array([0.0, 0.0, 1.0, 0.0])
        root.is_instantiated = terminal.is_instantiated = other.is_instantiated = True
        self.assertTrue(terminal.is_terminal)
        terminal.v = terminal.z = terminal.v_target = -10.0
        terminal.on_terminal_path = True
        other.z = 10.0
        backpropagate_search(root, binary_hex_targets=True)
        compute_target_outcomes(root, binary_hex_targets=True)
        self.assertGreater(math.tanh(root.v_target), 0.999)
        self.assertGreater(math.tanh(root.z), 0.999)
        self.assertTrue(root.on_terminal_path)
        self.assertFalse(other.on_terminal_path)

    def test_binary_action_weights_equal_normalized_unique_win_probabilities(self):
        child_values = np.array([-0.9, 0.2, 0.6])
        win = (1 - np.tanh(child_values)) / 2
        unique_win = np.array([win[i] * np.prod(np.delete(1 - win, i)) for i in range(len(win))])
        np.testing.assert_allclose(search_action_weights(child_values, 1.0, True),
                                   unique_win / unique_win.sum())

    def test_outcome_loss_uses_only_the_weight_of_supervised_positions(self):
        class ConstantPredictor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logit = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, states):
                value = self.logit.expand(len(states), 1)
                return value.expand(-1, 4), value, value

        config = Config(board_size=2, device="cpu", normalize_outcome_weights=True)
        buffer = ReplayBuffer(3)
        buffer.add_samples([
            TrainingSample(np.zeros((2, 2, 2)), np.full(4, 0.25), 0.0,
                           outcome, weight, np.ones(4), valid)
            for outcome, weight, valid in [(1.0, 1, True), (-1.0, 3, True), (10.0, 100, False)]
        ])
        model = ConstantPredictor()
        losses = train_network(model, buffer, config, torch.optim.SGD(model.parameters(), lr=0.0))
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.ones(2), torch.sigmoid(torch.tensor([1.0, -1.0])), reduction="none",
        )
        self.assertAlmostEqual(losses["outcome_loss"], (expected[0] + 3 * expected[1]).item() / 4)

    def test_corrected_self_play_and_optimizer_step(self):
        torch.set_num_threads(1)
        torch.manual_seed(12345)
        np.random.seed(12345)
        config = Config(
            board_size=2, num_channels=4, num_res_blocks=1, head_channels=2,
            num_batches=2, num_particles=8, device="cpu", batch_size=256,
            outcome_value_bootstrap=True, explored_policy_targets=True,
            normalize_outcome_weights=True, binary_hex_targets=True,
        )
        model = ProbZeroNet(2, 4, 1, 2)
        samples = self_play_trajectory(model, config)
        self.assertTrue(samples)
        self.assertTrue(any(sample.on_terminal_path for sample in samples))
        for sample in samples:
            self.assertLessEqual(sample.search_policy.sum(), 1.000001)
            self.assertTrue(np.all(sample.search_policy[sample.policy_mask == 0] == 0))
        buffer = ReplayBuffer(len(samples))
        buffer.add_samples(samples)
        losses = train_network(model, buffer, config, torch.optim.Adam(model.parameters()))
        self.assertGreater(losses["total_loss"], 0)
        self.assertTrue(all(math.isfinite(loss) for loss in losses.values()))
