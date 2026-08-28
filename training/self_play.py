"""
ProbZero Self-Play & Data Extraction.

Implements:
- Phase 3: ComputeTargetOutcomes (ground-truth outcome targets, post-game)
- Phase 4: SelfPlayTrajectory (full-tree data extraction)
"""

import math
import numpy as np
import torch
from typing import Dict, List, NamedTuple, Optional, Set, Tuple

from hex.game import HexState, HexGame
from probzero.node import SearchNode
from probzero.search import (
    execute_simulation_batch, softmax, safe_arctanh
)
from config import Config


# ── Training Sample ──────────────────────────────────────────────────────────

class TrainingSample(NamedTuple):
    """Single training sample extracted from the search tree."""
    state_encoding: np.ndarray    # (2, N, N) board encoding
    search_policy: np.ndarray     # (N*N,) search policy distribution
    value_logit: float            # v(s) search-updated value logit
    outcome_logit: float          # z(s) search-updated outcome logit
    weight: float                 # Visit count (sample weight)
    legal_mask: np.ndarray        # (N*N,) binary mask of legal actions
    on_terminal_path: bool        # Whether node is on a terminal path


# ── Phase 3: Ground-Truth Outcome Targets ────────────────────────────────────

def compute_target_outcomes(
    node: SearchNode,
    tau: float = 1.0,
    visited: Optional[Set[int]] = None,
):
    """
    Phase 3: Propagate ground-truth outcome targets (z) up terminal paths.

    After a game ends, this function ripples the terminal outcomes back
    through the search tree, weighted by the heuristic search values (v).

    Only nodes on terminal paths receive meaningful z updates.
    Non-terminal-path nodes retain their network z values.

    Args:
        node: Current node to process.
        tau: Temperature for softmax weighting.
        visited: Set of visited node ids to prevent cycles.
    """
    if visited is None:
        visited = set()

    node_id = id(node)
    if node_id in visited:
        return
    visited.add(node_id)

    if node.is_terminal:
        # Terminal z is already set (hardcoded logit from search)
        return

    if not node.is_instantiated:
        return

    # Recurse into children on terminal paths (bottom-up)
    # for action, child in node.children.items():
    #     if child.on_terminal_path:
    #         compute_target_outcomes(child, tau, visited)

    for action in node.explored_actions:
        child = node.children[action]
        if child.on_terminal_path:
            compute_target_outcomes(child, tau, visited)

    explored = node.explored_actions
    if not explored:
        return

    # Only compute z from explored children that are on terminal paths
    terminal_children = [a for a in explored if node.children[a].on_terminal_path]

    if not terminal_children:
        # No terminal-path children — z stays at network value
        return

    # ── Derive weights using heuristic search values v ───────────────────
    # Use ALL explored children for weighting (same as backprop)
    child_values = np.array(
        [node.children[a].v for a in terminal_children], dtype=np.float64
    )
    weight_logits = -child_values / max(tau, 1e-8)
    W = softmax(weight_logits)

    # ── Compute ground-truth expectation E[z] ────────────────────────────
    # E[z] = Σ W_s' · (-tanh(z(s'))) over explored children
    E_z = 0.0
    for i, action in enumerate(terminal_children):
        E_z += W[i] * (-math.tanh(node.children[action].z))

    # ── Invert to logit space ────────────────────────────────────────────
    node.z = safe_arctanh(E_z)


# ── Phase 4: Self-Play Trajectory ────────────────────────────────────────────

def self_play_trajectory(
    model: torch.nn.Module,
    config: Config,
) -> List[TrainingSample]:
    """
    Phase 4: Execute a complete self-play game and extract the full-tree dataset.

    1. Play the game to completion using ProbZero search.
    2. Post-game: compute ground-truth outcome targets from terminal paths.
    3. Extract training samples from ALL sufficiently-explored nodes.

    Args:
        model: ProbZeroNet for inference.
        config: Hyperparameters.

    Returns:
        List of TrainingSample from the entire search graph.
    """
    device = config.resolve_device()
    game = HexGame(config.board_size)
    state = game.initial_state()

    # Global transposition table persists across the entire game
    transposition_table: Dict[int, SearchNode] = {}

    # Create root node
    root = SearchNode(state)
    transposition_table[state.hash()] = root

    # Keep track of the original game root for post-game processing
    original_root = root

    # ── Play the game ────────────────────────────────────────────────────
    move_count = 0

    execute_simulation_batch(
                    root=root,
                    V=1,
                    model=model,
                    transposition_table=transposition_table,
                    tau=config.temperature,
                    terminal_logit=config.terminal_logit,
                    device=device,
                )

    while not state.is_terminal():
        # Execute B batches of probabilistic search
        for b in range(config.num_batches):
            execute_simulation_batch(
                root=root,
                V=config.num_particles,
                model=model,
                transposition_table=transposition_table,
                tau=config.temperature,
                terminal_logit=config.terminal_logit,
                device=device,
            )

        # Sample action from the updated search policy
        policy = root.get_search_policy()
        legal = root.legal_actions
        possible_actions = root.explored_actions

        if not legal:
            break  # No legal moves (shouldn't happen in Hex)

        # Mask to legal actions and renormalize
        legal_policy = np.zeros_like(policy)
        for a in possible_actions:
            legal_policy[a] = policy[a]
        total = legal_policy.sum()
        if total > 0:
            legal_policy /= total
        else:
            # Uniform fallback
            for a in legal:
                legal_policy[a] = 1.0 / len(legal)

        # Sample action
        action = np.random.choice(len(legal_policy), p=legal_policy)

        # Advance game
        state = state.apply(action)
        move_count += 1

        # Reuse subtree: advance root to the chosen child
        if action in root.children:
            root = root.children[action]
        else:
            # Child wasn't expanded — create new root
            # root = SearchNode(state)
            # h = state.hash()
            # if h in transposition_table:
            #     root = transposition_table[h]
            # else:
            #     transposition_table[h] = root

            raise RuntimeError(f"Chosen action {action} not found in root children. ")

    # ── Post-game: Compute ground-truth outcomes along terminal paths ────
    compute_target_outcomes(original_root, config.temperature)

    # ── Extract full-tree dataset ────────────────────────────────────────
    dataset: List[TrainingSample] = []
    visited_extraction: Set[int] = set()

    _extract_samples(
        original_root, config, dataset, visited_extraction
    )

    return dataset


def _extract_samples(
    node: SearchNode,
    config: Config,
    dataset: List[TrainingSample],
    visited: Set[int],
):
    """
    Recursively extract training samples from all instantiated nodes.

    Only includes nodes that were "sufficiently explored" (visits >= threshold).
    """
    node_id = id(node)
    if node_id in visited:
        return
    visited.add(node_id)

    # Recurse into children first
    for action, child in node.children.items():
        _extract_samples(child, config, dataset, visited)

    # Only extract from instantiated, non-terminal, sufficiently-explored nodes
    if (node.is_instantiated
            and not node.is_terminal
            and node.visits >= config.min_visit_threshold):

        state_enc = node.state.encode()
        search_policy = node.get_search_policy()
        legal_mask = node.legal_mask

        sample = TrainingSample(
            state_encoding=state_enc,
            search_policy=search_policy,
            value_logit=node.v,
            outcome_logit=node.z,
            weight=float(node.visits),
            legal_mask=legal_mask,
            on_terminal_path=node.on_terminal_path,
        )
        dataset.append(sample)
