"""
ProbZero Self-Play & Data Extraction.

Implements:
- Phase 3: ComputeTargetOutcomes (ground-truth outcome targets, post-game)
- Phase 4: SelfPlayTrajectory (full-tree data extraction)
"""

import math
import numpy as np
import torch
from typing import Callable, Dict, List, NamedTuple, Optional, Set, Tuple

from hex.game import HexState, HexGame
from probzero.node import SearchNode
from probzero.search import (
    backpropagate_search, execute_simulation_batch, safe_arctanh, search_action_weights
)
from config import Config


# ── Training Sample ──────────────────────────────────────────────────────────

class TrainingSample(NamedTuple):
    """Single training sample extracted from the search tree."""
    state_encoding: np.ndarray    # (2, N, N) board encoding
    search_policy: np.ndarray     # (N*N,) search policy distribution
    value_logit: float            # Value training target in the search logit representation
    outcome_logit: float          # z(s) search-updated outcome logit
    weight: float                 # Visit count (sample weight)
    legal_mask: np.ndarray        # (N*N,) binary mask of legal actions
    on_terminal_path: bool        # Whether node is on a terminal path
    policy_mask: Optional[np.ndarray] = None  # Defaults to all legal moves


# ── Phase 3: Ground-Truth Outcome Targets ────────────────────────────────────

def compute_target_outcomes(
    node: SearchNode,
    tau: float = 1.0,
    visited: Optional[Set[int]] = None,
    *,
    binary_hex_targets: bool = False,
    refresh_graph: bool = False,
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

    explored = node.explored_actions
    for action in explored:
        child = node.children[action]
        if refresh_graph or binary_hex_targets or child.on_terminal_path:
            compute_target_outcomes(
                child, tau, visited, binary_hex_targets=binary_hex_targets, refresh_graph=refresh_graph,
            )

    terminal_children = [a for a in explored if node.children[a].on_terminal_path]
    if refresh_graph or binary_hex_targets:
        # A transposition can acquire another parent after the terminal flag
        # was first propagated. Recompute reachability through explored edges.
        node.on_terminal_path = bool(terminal_children)

    if not terminal_children:
        # No terminal-path children — z stays at network value
        return

    # ── Derive weights using heuristic search values v ───────────────────
    child_values = np.array(
        [node.children[a].v for a in terminal_children], dtype=np.float64
    )
    W = search_action_weights(child_values, tau, binary_hex_targets)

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
    *,
    observe_game: Optional[Callable] = None,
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
    played = []
    edge_counts = {} if observe_game is not None else None

    execute_simulation_batch(
        root=root,
        V=1,
        model=model,
        transposition_table=transposition_table,
        tau=config.temperature,
        terminal_logit=config.terminal_logit,
        device=device,
        binary_hex_targets=config.binary_hex_targets,
    )

    while not state.is_terminal():
        if observe_game is not None:
            played.append(root.state.hash())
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
                binary_hex_targets=config.binary_hex_targets,
                edge_counts=edge_counts, expansion_mix=config.expansion_mix,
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
    if config.refresh_graph:
        backpropagate_search(original_root, config.temperature,
                             binary_hex_targets=config.binary_hex_targets)
    compute_target_outcomes(
        original_root, config.temperature, binary_hex_targets=config.binary_hex_targets,
        refresh_graph=config.refresh_graph,
    )

    # ── Extract full-tree dataset ────────────────────────────────────────
    dataset: List[TrainingSample] = []
    visited_extraction: Set[int] = set()

    sample_keys = [] if observe_game is not None else None
    _extract_samples(original_root, config, dataset, visited_extraction, sample_keys)
    if observe_game is not None:
        observe_game(transposition_table, played, edge_counts, sample_keys, dataset)

    return dataset


def _extract_samples(
    node: SearchNode,
    config: Config,
    dataset: List[TrainingSample],
    visited: Set[int],
    sample_keys: Optional[List[int]] = None,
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
        _extract_samples(child, config, dataset, visited, sample_keys)

    # Only extract from instantiated, non-terminal, sufficiently-explored nodes
    if (node.is_instantiated
            and not node.is_terminal
            and node.visits >= config.min_visit_threshold):
        policy_mask = None
        if config.explored_policy_targets:
            explored = node.explored_actions
            if not explored:
                return
            policy_mask = np.zeros_like(node.legal_mask)
            policy_mask[explored] = 1.0

        state_enc = node.state.encode()
        search_policy = node.get_search_policy()
        if policy_mask is not None:
            # As in the C++ trainer, explored mass scales this sample's
            # policy loss. Conditioning the target would erase that signal.
            search_policy *= policy_mask
        legal_mask = node.legal_mask

        sample = TrainingSample(
            state_encoding=state_enc,
            search_policy=search_policy,
            value_logit=node.v_target if config.outcome_value_bootstrap else node.v,
            outcome_logit=node.z,
            weight=math.sqrt(node.visits) if config.sqrt_visits else float(node.visits) ** config.visit_power,
            legal_mask=legal_mask,
            on_terminal_path=node.on_terminal_path,
            policy_mask=policy_mask,
        )
        dataset.append(sample)
        if sample_keys is not None:
            sample_keys.append(node.state.hash())
