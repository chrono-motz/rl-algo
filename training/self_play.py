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
    prepare_simulation_batch,
    apply_simulation_results,
    backpropagate_search,
    softmax,
    safe_arctanh,
)
from config import Config

from multiprocessing import Queue
import traceback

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

def request_inference(
    request_queue: Queue,
    result_queue: Queue,
    batch_encodings: List[np.ndarray],
):
    """
    Stack this game's states into one contiguous batch before
    sending them through the multiprocessing queue.
    """

    if batch_encodings:
        batch_array = np.stack(
            batch_encodings,
            axis=0,
        )
    else:
        batch_array = None

    request_queue.put(
        ("INFER", batch_array)
    )

    return result_queue.get()

def _self_play_worker_impl(
    request_queue: Queue,
    result_queue: Queue,
    config: Config,
) -> None:
    """
    Execute one complete self-play game inside a worker process.

    The worker owns:
        - game state
        - root SearchNode
        - complete search DAG
        - transposition table
        - MCTS routing / backpropagation

    The worker does NOT own the neural-network model.

    Whenever neural-network inference is required, encoded states
    are sent to the main process through request_queue. The worker
    waits for predictions on result_queue.

    When the game finishes, the worker sends the final dataset to
    the main process using the ("DONE", dataset) message.
    """

    game = HexGame(config.board_size)
    state = game.initial_state()

    # Global transposition table persists across the entire game.
    transposition_table: Dict[int, SearchNode] = {}

    # Create root node.
    root = SearchNode(state)
    transposition_table[state.hash()] = root

    # Keep the original root for post-game processing.
    original_root = root

    # ──────────────────────────────────────────────────────────────
    # Local helper: perform ONE simulation batch.
    # ──────────────────────────────────────────────────────────────

    def simulation_batch(
        root: SearchNode,
        V: int,
    ):
        """
        Prepare a simulation batch locally, request NN inference
        from the main process, then apply the returned predictions
        locally.
        """

        active_nodes, batch_encodings = prepare_simulation_batch(
            root=root,
            V=V,
            transposition_table=transposition_table,
            tau=config.temperature,
            terminal_logit=config.terminal_logit,
        )

        # Every worker sends exactly one message per simulation
        # round, even if it has no NN work. This is important later
        # because the main process will use these messages as a
        # synchronization barrier.
        predictions = request_inference(
            request_queue=request_queue,
            result_queue=result_queue,
            batch_encodings=batch_encodings,
        )

        if not active_nodes:
            # Terminal nodes / already-instantiated nodes were enough.
            backpropagate_search(root, config.temperature)
            return

        (
            policy_logits,
            value_logits,
            outcome_logits,
        ) = predictions

        apply_simulation_results(
            root=root,
            active_nodes=active_nodes,
            policy_logits=policy_logits,
            value_logits=value_logits,
            outcome_logits=outcome_logits,
            transposition_table=transposition_table,
            tau=config.temperature,
        )

    # ──────────────────────────────────────────────────────────────
    # Initial root evaluation
    # ──────────────────────────────────────────────────────────────

    simulation_batch(
        root=root,
        V=1,
    )

    # ──────────────────────────────────────────────────────────────
    # Play the game
    # ──────────────────────────────────────────────────────────────

    while not state.is_terminal():

        # Execute B batches of probabilistic search.
        for _ in range(config.num_batches):
            simulation_batch(
                root=root,
                V=config.num_particles,
            )

        # ── Sample action from updated search policy ──────────────

        policy = root.get_search_policy()
        legal = root.legal_actions
        possible_actions = root.explored_actions

        if not legal:
            break

        # Mask to legal actions and renormalize.
        legal_policy = np.zeros_like(policy)

        for action in possible_actions:
            legal_policy[action] = policy[action]

        total = legal_policy.sum()

        if total > 0:
            legal_policy /= total
        else:
            for action in legal:
                legal_policy[action] = 1.0 / len(legal)

        # Sample action.
        action = np.random.choice(
            len(legal_policy),
            p=legal_policy,
        )

        # Advance game.
        state = state.apply(action)

        # Reuse subtree.
        if action in root.children:
            root = root.children[action]
        else:
            raise RuntimeError(
                f"Chosen action {action} not found in root children."
            )

    # ──────────────────────────────────────────────────────────────
    # Post-game target computation
    # ──────────────────────────────────────────────────────────────

    compute_target_outcomes(
        original_root,
        config.temperature,
    )

    # ──────────────────────────────────────────────────────────────
    # Extract training data
    # ──────────────────────────────────────────────────────────────

    dataset: List[TrainingSample] = []
    visited_extraction: Set[int] = set()

    _extract_samples(
        original_root,
        config,
        dataset,
        visited_extraction,
    )

    # Tell the coordinator that this worker has permanently finished.
    request_queue.put(("DONE", dataset))

def self_play_worker(
    request_queue: Queue,
    result_queue: Queue,
    config: Config,
) -> None:
    """
    Safe process entry point.

    Converts an unexpected worker exception into an ERROR message
    so the coordinator does not wait forever for a response.
    """
    try:
        _self_play_worker_impl(
            request_queue,
            result_queue,
            config,
        )

    except Exception:
        request_queue.put(
            (
                "ERROR",
                traceback.format_exc(),
            )
        )

        # Re-raise so the process also has a non-zero exit code.
        raise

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
