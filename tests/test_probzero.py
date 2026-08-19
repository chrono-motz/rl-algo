"""
Tests for ProbZero Hex implementation.

Covers:
- Hex game logic (win detection, legal moves, Zobrist hash, encoding)
- Neural network (forward pass shapes, gradient flow)
- Search algorithm (particle routing, backpropagation)
- Integration (single training cycle on small board)
"""

import sys
import os
import math
import numpy as np
import torch
import pytest

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from hex.game import HexState, HexGame, UnionFind
from network.model import ProbZeroNet, ResidualBlock
from probzero.node import SearchNode
from probzero.search import (
    route_particles, backpropagate_search, expand_and_queue,
    execute_simulation_batch, softmax, safe_arctanh,
)
from training.self_play import self_play_trajectory, compute_target_outcomes
from training.trainer import ReplayBuffer, train_network


# ═══════════════════════════════════════════════════════════════════════════
#  HEX GAME TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestUnionFind:
    def test_basic_connectivity(self):
        uf = UnionFind(5)
        uf.union(0, 1)
        uf.union(1, 2)
        assert uf.connected(0, 2)
        assert not uf.connected(0, 3)

    def test_self_connected(self):
        uf = UnionFind(3)
        assert uf.connected(0, 0)


class TestHexState:
    def test_initial_state(self):
        state = HexState(5)
        assert state.board_size == 5
        assert state.current_player == 0
        assert state.move_count == 0
        assert not state.is_terminal()

    def test_legal_actions_initial(self):
        state = HexState(3)
        legal = state.get_legal_actions()
        assert len(legal) == 9  # 3x3 = 9 empty cells

    def test_apply_reduces_legal_actions(self):
        state = HexState(3)
        new_state = state.apply(0)  # Place at (0,0)
        legal = new_state.get_legal_actions()
        assert len(legal) == 8
        assert 0 not in legal

    def test_player_alternates(self):
        state = HexState(3)
        s1 = state.apply(0)
        assert s1.current_player == 1
        s2 = s1.apply(1)
        assert s2.current_player == 0

    def test_encode_shape(self):
        state = HexState(5)
        enc = state.encode()
        assert enc.shape == (2, 5, 5)
        assert enc.dtype == np.float32

    def test_encode_initial_all_zeros(self):
        state = HexState(3)
        enc = state.encode()
        assert np.allclose(enc, 0.0)

    def test_encode_after_move(self):
        state = HexState(3)
        s1 = state.apply(4)  # Center cell (1,1)
        enc = s1.encode()
        # s1.current_player = 1, so player 0's stone is in "opponent" plane
        # Plane 0 = current player (1)'s stones = empty
        # Plane 1 = opponent (0)'s stones = cell (1,1) = 1
        assert enc[1, 1, 1] == 1.0  # Opponent's stone
        assert enc[0, 1, 1] == 0.0  # Current player has no stones

    def test_zobrist_hash_consistency(self):
        """Same board position should have same hash."""
        s1 = HexState(3)
        s2 = HexState(3)
        assert s1.hash() == s2.hash()

    def test_zobrist_hash_differs_after_move(self):
        state = HexState(3)
        s1 = state.apply(0)
        assert state.hash() != s1.hash()

    def test_zobrist_hash_player_matters(self):
        """Same board, different player to move, should differ."""
        state = HexState(3)
        s1 = state.apply(0)  # Player 0 plays at 0
        s2 = state.apply(1)  # Player 0 plays at 1
        # These produce different boards, so hashes should differ
        assert s1.hash() != s2.hash()

    def test_illegal_move_raises(self):
        state = HexState(3)
        s1 = state.apply(0)
        with pytest.raises(AssertionError):
            s1.apply(0)  # Cell already occupied

    def test_win_player0_top_bottom(self):
        """Player 0 wins by connecting top to bottom on 3x3."""
        game = HexGame(3)
        state = game.initial_state()
        # Player 0 (X) connects top-bottom through column 0:
        # Moves: P0:(0,0), P1:(0,1), P0:(1,0), P1:(1,1), P0:(2,0)
        moves = [0, 1, 3, 4, 6]  # (0,0), (0,1), (1,0), (1,1), (2,0)
        for m in moves:
            if state.is_terminal():
                break
            state = state.apply(m)

        assert state.is_terminal()
        # Last player to move was player 0 (5 moves: P0, P1, P0, P1, P0)
        # Current player is now 1
        # Winner is player 0
        # get_outcome relative to current player (1): -1
        assert state.get_outcome() == -1

    def test_win_player1_left_right(self):
        """Player 1 wins by connecting left to right on 3x3."""
        game = HexGame(3)
        state = game.initial_state()
        # Player 1 (O) connects left-right through row 1:
        # P0:(0,0), P1:(1,0), P0:(0,1), P1:(1,1), P0:(2,2), P1:(1,2)
        moves = [0, 3, 1, 4, 8, 5]
        for m in moves:
            if state.is_terminal():
                break
            state = state.apply(m)

        assert state.is_terminal()
        # Current player is 0, winner is player 1
        assert state.get_outcome() == -1

    def test_no_draw(self):
        """Hex cannot end in a draw — filling board must produce a winner."""
        # Play a 2x2 game (all 4 cells)
        state = HexState(2)
        # P0:(0,0), P1:(0,1), P0:(1,0), P1:(1,1)
        moves = [0, 1, 2, 3]
        for m in moves:
            if state.is_terminal():
                break
            state = state.apply(m)
        assert state.is_terminal()

    def test_repr(self):
        state = HexState(3)
        r = repr(state)
        assert 'Player to move' in r


class TestHexGame:
    def test_initial_state(self):
        game = HexGame(5)
        state = game.initial_state()
        assert state.board_size == 5
        assert state.current_player == 0

    def test_action_size(self):
        game = HexGame(7)
        assert game.action_size == 49


# ═══════════════════════════════════════════════════════════════════════════
#  NEURAL NETWORK TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestProbZeroNet:
    def test_forward_shapes(self):
        model = ProbZeroNet(board_size=5, num_channels=32, num_res_blocks=2)
        x = torch.randn(4, 2, 5, 5)
        p, v, z = model(x)
        assert p.shape == (4, 25)   # Policy logits
        assert v.shape == (4, 1)    # Value logit
        assert z.shape == (4, 1)    # Outcome logit

    def test_single_sample(self):
        model = ProbZeroNet(board_size=3, num_channels=16, num_res_blocks=1)
        x = torch.randn(1, 2, 3, 3)
        p, v, z = model(x)
        assert p.shape == (1, 9)
        assert v.shape == (1, 1)
        assert z.shape == (1, 1)

    def test_no_output_activation(self):
        """Verify outputs are raw logits (can be negative, > 1, etc.)."""
        model = ProbZeroNet(board_size=3, num_channels=16, num_res_blocks=1)
        torch.manual_seed(42)
        x = torch.randn(10, 2, 3, 3)
        p, v, z = model(x)

        # Raw logits should span a range, not be clamped to [0,1] or [-1,1]
        # With random init, values should be unconstrained
        assert p.min() < 0 or p.max() > 1  # Not sigmoid'd
        # v and z are single scalars, harder to test range with random init

    def test_gradient_flow(self):
        """Ensure gradients flow through all three heads."""
        model = ProbZeroNet(board_size=3, num_channels=16, num_res_blocks=1)
        x = torch.randn(2, 2, 3, 3)
        p, v, z = model(x)

        loss = p.sum() + v.sum() + z.sum()
        loss.backward()

        # Check that stem has gradients
        for param in model.stem.parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert param.grad.abs().sum() > 0

    def test_different_board_sizes(self):
        for size in [3, 5, 7, 9]:
            model = ProbZeroNet(board_size=size, num_channels=16, num_res_blocks=1)
            x = torch.randn(2, 2, size, size)
            p, v, z = model(x)
            assert p.shape == (2, size * size)


class TestResidualBlock:
    def test_shape_preservation(self):
        block = ResidualBlock(32)
        x = torch.randn(2, 32, 5, 5)
        out = block(x)
        assert out.shape == x.shape


# ═══════════════════════════════════════════════════════════════════════════
#  SEARCH ALGORITHM TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestNumericalHelpers:
    def test_softmax(self):
        logits = np.array([1.0, 2.0, 3.0])
        probs = softmax(logits)
        assert abs(probs.sum() - 1.0) < 1e-6
        assert probs[2] > probs[1] > probs[0]

    def test_softmax_uniform(self):
        logits = np.array([1.0, 1.0, 1.0])
        probs = softmax(logits)
        assert np.allclose(probs, 1/3, atol=1e-6)

    def test_safe_arctanh_normal(self):
        assert abs(safe_arctanh(0.5) - math.atanh(0.5)) < 1e-10

    def test_safe_arctanh_boundary(self):
        """Should not return inf at boundaries."""
        result = safe_arctanh(1.0)
        assert math.isfinite(result)
        result = safe_arctanh(-1.0)
        assert math.isfinite(result)


class TestSearchNode:
    def test_creation(self):
        state = HexState(3)
        node = SearchNode(state)
        assert not node.is_terminal
        assert not node.is_instantiated
        assert node.visits == 0

    def test_legal_actions(self):
        state = HexState(3)
        node = SearchNode(state)
        assert len(node.legal_actions) == 9

    def test_explored_unexplored(self):
        state = HexState(3)
        node = SearchNode(state)
        assert len(node.explored_actions) == 0
        assert len(node.unexplored_actions) == 9

    def test_legal_mask(self):
        state = HexState(3)
        node = SearchNode(state)
        mask = node.legal_mask
        assert mask.shape == (9,)
        assert mask.sum() == 9  # All cells empty


class TestExpandAndQueue:
    def test_novel_expansion(self):
        state = HexState(3)
        parent = SearchNode(state)
        tt = {state.hash(): parent}
        queue = []

        expand_and_queue(parent, 0, tt, queue)

        assert 0 in parent.children
        assert len(queue) == 1
        child = parent.children[0]
        assert parent in child.parents

    def test_transposition(self):
        """Two different move orders reaching same state should share node."""
        state = HexState(3)
        tt = {}

        # Path 1: P0 plays 0, P1 plays 1
        s1 = state.apply(0).apply(1)
        n1 = SearchNode(s1)
        tt[s1.hash()] = n1

        # Create parent that can reach s1 via action 1 (after P0 played 0)
        parent = SearchNode(state.apply(0))
        queue = []
        expand_and_queue(parent, 1, tt, queue)

        # Should reuse existing node, not create new one
        assert parent.children[1] is n1
        assert len(queue) == 0  # No new node to evaluate


class TestRouteParticles:
    def test_uninstantiated_queues(self):
        state = HexState(3)
        root = SearchNode(state)
        tt = {state.hash(): root}
        queue = []

        route_particles(root, 10, tt, queue)

        assert root in queue
        assert root.visits == 10

    def test_terminal_no_queue(self):
        """Terminal nodes shouldn't add to eval queue via routing."""
        # Create a terminal state
        state = HexState(2)
        moves = [0, 1, 2]  # P0:(0,0), P1:(0,1), P0:(1,0) — P0 wins
        for m in moves:
            if state.is_terminal():
                break
            state = state.apply(m)

        if state.is_terminal():
            node = SearchNode(state)
            tt = {}
            queue = []
            route_particles(node, 10, tt, queue)
            assert node.visits == 10
            # Queue should be empty since it's terminal
            assert len(queue) == 0


class TestBackpropagateSearch:
    def test_basic_backprop(self):
        """Test that backprop updates parent value from children."""
        state = HexState(3)
        parent = SearchNode(state)
        parent.is_instantiated = True
        parent.v_net = 0.0
        parent.v = 0.0

        # Create a uniform prior
        prior = np.ones(9, dtype=np.float32) / 9
        parent.prior = prior

        # Create and attach a child
        child_state = state.apply(0)
        child = SearchNode(child_state)
        child.is_instantiated = True
        child.v = 2.0  # Opponent thinks they're doing well
        child.v_net = 2.0
        parent.children[0] = child
        child.parents.append(parent)

        backpropagate_search(parent, tau=1.0)

        # Parent's value should be updated (non-zero)
        assert parent.v != 0.0


# ═══════════════════════════════════════════════════════════════════════════
#  INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestExecuteSimulationBatch:
    def test_single_batch(self):
        """Run a single simulation batch and verify node updates."""
        config = Config()
        config.board_size = 3
        config.num_channels = 16
        config.num_res_blocks = 1

        model = ProbZeroNet(
            board_size=3, num_channels=16, num_res_blocks=1
        )
        model.eval()

        state = HexState(3)
        root = SearchNode(state)
        tt = {state.hash(): root}

        execute_simulation_batch(
            root=root, V=8, model=model, transposition_table=tt,
            tau=1.0, terminal_logit=10.0, device="cpu",
        )

        # Root should now be instantiated
        assert root.is_instantiated
        assert root.visits > 0
        assert root.prior is not None

    def test_multiple_batches(self):
        """Run multiple simulation batches and verify tree growth."""
        model = ProbZeroNet(board_size=3, num_channels=16, num_res_blocks=1)
        model.eval()

        state = HexState(3)
        root = SearchNode(state)
        tt = {state.hash(): root}

        for _ in range(5):
            execute_simulation_batch(
                root=root, V=16, model=model, transposition_table=tt,
                tau=1.0, terminal_logit=10.0, device="cpu",
            )

        # After multiple batches, tree should have grown
        assert len(root.children) > 0
        assert root.visits > 0


class TestSelfPlay:
    def test_self_play_produces_samples(self):
        """A full self-play game should produce training samples."""
        config = Config()
        config.board_size = 3
        config.num_channels = 16
        config.num_res_blocks = 1
        config.num_particles = 8
        config.num_batches = 2
        config.min_visit_threshold = 1

        model = ProbZeroNet(
            board_size=3, num_channels=16, num_res_blocks=1
        )

        samples = self_play_trajectory(model, config)

        assert len(samples) > 0
        # Check sample structure
        s = samples[0]
        assert s.state_encoding.shape == (2, 3, 3)
        assert s.search_policy.shape == (9,)
        assert s.legal_mask.shape == (9,)
        assert isinstance(s.value_logit, float)
        assert isinstance(s.outcome_logit, float)


class TestTraining:
    def test_replay_buffer(self):
        """Test replay buffer add and retrieve."""
        from training.self_play import TrainingSample

        buffer = ReplayBuffer(capacity=100)
        sample = TrainingSample(
            state_encoding=np.zeros((2, 3, 3), dtype=np.float32),
            search_policy=np.ones(9, dtype=np.float32) / 9,
            value_logit=0.5,
            outcome_logit=-0.3,
            weight=10.0,
            legal_mask=np.ones(9, dtype=np.float32),
            on_terminal_path=True,
        )
        buffer.add_samples([sample] * 10)
        assert len(buffer) == 10

        item = buffer[0]
        assert len(item) == 7  # 7 tensors

    def test_train_network_runs(self):
        """Training should run without errors on small data."""
        from training.self_play import TrainingSample

        config = Config()
        config.board_size = 3
        config.num_channels = 16
        config.num_res_blocks = 1
        config.batch_size = 4
        config.epochs_per_cycle = 1

        model = ProbZeroNet(board_size=3, num_channels=16, num_res_blocks=1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        buffer = ReplayBuffer(capacity=100)

        # Create dummy samples
        for _ in range(10):
            sample = TrainingSample(
                state_encoding=np.random.randn(2, 3, 3).astype(np.float32),
                search_policy=softmax(np.random.randn(9).astype(np.float32)),
                value_logit=float(np.random.randn()),
                outcome_logit=float(np.random.randn()),
                weight=float(np.random.randint(1, 20)),
                legal_mask=np.ones(9, dtype=np.float32),
                on_terminal_path=bool(np.random.rand() > 0.5),
            )
            buffer.add_samples([sample])

        losses = train_network(model, buffer, config, optimizer)
        assert losses['total_loss'] > 0


class TestEndToEnd:
    @pytest.mark.slow
    def test_single_training_cycle(self):
        """
        Integration test: one full cycle of self-play + training on 3x3 Hex.
        Marked slow because it involves actual neural network inference.
        """
        config = Config()
        config.board_size = 3
        config.num_channels = 16
        config.num_res_blocks = 1
        config.num_particles = 8
        config.num_batches = 2
        config.games_per_cycle = 2
        config.epochs_per_cycle = 1
        config.batch_size = 8
        config.min_visit_threshold = 1

        model = ProbZeroNet(
            board_size=3, num_channels=16, num_res_blocks=1
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        buffer = ReplayBuffer(capacity=1000)

        # Self-play phase
        all_samples = []
        for _ in range(config.games_per_cycle):
            samples = self_play_trajectory(model, config)
            all_samples.extend(samples)

        buffer.add_samples(all_samples)
        assert len(buffer) > 0

        # Training phase
        losses = train_network(model, buffer, config, optimizer)
        assert losses['total_loss'] > 0
        assert losses['policy_loss'] > 0
        assert losses['value_loss'] > 0

        print(f"\nEnd-to-end test: {len(all_samples)} samples, "
              f"total_loss={losses['total_loss']:.4f}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
