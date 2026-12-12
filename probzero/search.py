"""
ProbZero Core Search Algorithm.

Implements:
- Phase 1: RouteParticles (probabilistic particle routing with bucket mechanism)
- Phase 2: BackpropagateSearch (search value backpropagation)
- Section S2: ExpandAndQueue (DAG expansion with transposition table)
- Section S3: ExecuteSimulationBatch (batched inference coordinator)
"""

import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Set, Tuple

from probzero.node import SearchNode


# ── Numerical Helpers ────────────────────────────────────────────────────────

# Clamp range for arctanh to avoid ±inf
_ARCTANH_CLAMP = 1.0 - 1e-7


def safe_arctanh(x: float) -> float:
    """Numerically stable arctanh: clamp input to (-1, 1)."""
    x = max(-_ARCTANH_CLAMP, min(_ARCTANH_CLAMP, x))
    return math.atanh(x)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a 1D array."""
    logits = logits - np.max(logits)
    exp = np.exp(logits)
    return exp / (exp.sum() + 1e-30)


# ── Phase 1: Probabilistic Particle Routing ──────────────────────────────────

def route_particles(
    node: SearchNode,
    V: int,
    transposition_table: Dict[int, SearchNode],
    eval_queue: List[SearchNode],
    tau: float = 1.0,
    *,
    expansion_mix: float = 0.0,
    edge_counts: Optional[Dict[Tuple[int, int], int]] = None,
):
    """
    Phase 1: Route V particles down the search DAG via probabilistic sampling.

    At each node, particles are distributed among explored children
    and an "unexplored bucket" based on the prior policy. Particles
    routed to the bucket cause new nodes to be expanded.

    Args:
        node: Current search node.
        V: Number of particles to route.
        transposition_table: Global hash → SearchNode mapping for DAG.
        eval_queue: Accumulates newly expanded nodes needing NN evaluation.
        tau: Temperature (used if needed; primary routing uses prior).
    """
    if V <= 0:
        return 0
    if node.is_terminal:
        # Count revisits here and propagate their volume to the ancestors.
        node.visits += V
        return V

    if not node.is_instantiated:
        if node not in eval_queue:
            eval_queue.append(node)
        return 0

    explored = node.explored_actions
    unexplored = node.unexplored_actions
    if not explored and not unexplored:
        return 0

    prior = node.prior
    if prior is None:
        return 0

    dist_probs = [prior[a] for a in explored]
    if unexplored:
        dist_probs.append(sum(prior[a] for a in unexplored))
    dist_probs = np.array(dist_probs, dtype=np.float64)
    vol = 0

    # Normalize to sum to 1.0
    total = dist_probs.sum()
    if total <= 0:
        # Uniform fallback
        dist_probs = np.ones_like(dist_probs) / len(dist_probs)
    else:
        dist_probs /= total

    # ── Multinomial sampling of particle assignments ─────────────────────
    try:
        assignments = np.random.multinomial(V, dist_probs)
    except ValueError:
        # Fallback: distribute evenly
        assignments = np.zeros(len(dist_probs), dtype=int)
        assignments[0] = V

    # Split assignments into explored children and bucket
    V_explored = {}
    for i, action in enumerate(explored):
        if assignments[i] > 0:
            V_explored[action] = int(assignments[i])

    V_bucket = int(assignments[-1]) if unexplored else 0

    # ── Route particles to explored children ─────────────────────────────
    for action, v_count in V_explored.items():
        if v_count > 0 and action in node.children:
            if edge_counts is not None:
                key = (node.state.hash(), action)
                edge_counts[key] = edge_counts.get(key, 0) + v_count
            vol += route_particles(
                node.children[action], v_count,
                transposition_table, eval_queue, tau, expansion_mix=expansion_mix, edge_counts=edge_counts
            )

    # ── Expand from unexplored bucket ────────────────────────────────────
    if V_bucket > 0 and unexplored:
        # Sort unexplored by prior descending
        sorted_unexplored = sorted(unexplored, key=lambda a: prior[a], reverse=True)

        # Pop the top V_bucket actions
        to_expand = sorted_unexplored[:V_bucket]
        if expansion_mix and V_bucket < len(unexplored):
            # Each slot chooses the current best or a random remaining move.
            to_expand = []
            for _ in range(V_bucket):
                index = np.random.randint(len(sorted_unexplored)) if np.random.random() < expansion_mix else 0
                to_expand.append(sorted_unexplored.pop(index))

        vol += len(to_expand)

        for action in to_expand:
            if edge_counts is not None:
                key = (node.state.hash(), action)
                edge_counts[key] = edge_counts.get(key, 0) + 1
            expand_and_queue(node, action, transposition_table, eval_queue)

    node.visits += vol
    return vol


# ── Section S2: DAG Expansion ────────────────────────────────────────────────

def expand_and_queue(
    parent: SearchNode,
    action: int,
    transposition_table: Dict[int, SearchNode],
    eval_queue: List[SearchNode],
):
    """
    Section S2: Expand a child node, handling transpositions via the DAG.

    If the resulting state has been seen before (transposition), we link
    the existing node as a child instead of creating a duplicate.

    Args:
        parent: Parent search node.
        action: Action to apply.
        transposition_table: Global hash → SearchNode mapping.
        eval_queue: Queue of nodes needing NN evaluation.
    """
    # child_state = parent.state.apply(action)
    # h = child_state.hash()

    # if h in transposition_table:
    #     # Transposition: reuse existing node
    #     target = transposition_table[h]
    #     if parent not in target.parents:
    #         target.parents.append(parent)
    #     parent.children[action] = target
    # else:
    #     # Novel state: create new node
    #     new_node = SearchNode(child_state)
    #     new_node.parents.append(parent)
    #     transposition_table[h] = new_node
    #     parent.children[action] = new_node

    #     # Queue for neural network evaluation (unless terminal)
    #     if new_node.is_terminal:
    #         # Terminal nodes get hardcoded logits — handled in batch coordinator
    #         eval_queue.append(new_node)
    #     else:
    #         eval_queue.append(new_node)

    eval_queue.append(parent.children[action])  # Queue for NN evaluation (handled in batch coordinator6)


# ── Phase 2: Search Value Backpropagation ────────────────────────────────────

def search_action_weights(child_values: np.ndarray, tau: float, binary_hex_targets: bool) -> np.ndarray:
    # In no-draw Hex, the probability that a move alone wins is its win
    # probability times every other move's loss probability. Normalizing
    # cancels the common product of loss probabilities and leaves win odds.
    # Under p(win) = (1 + tanh(logit)) / 2, log odds are 2 * logit.
    scale = 2.0 if binary_hex_targets else 1.0
    return softmax(-scale * child_values / max(tau, 1e-8))


def backpropagate_search(
    node: SearchNode,
    tau: float = 1.0,
    visited: Optional[Set[int]] = None,
    *,
    binary_hex_targets: bool = False,
):
    """
    Phase 2: Bottom-up backpropagation of search values.

    Updates v(s) by computing a weighted expectation over explored children,
    where weights are derived from softmax(-v(s')/τ) and combined with
    the neural network's original value estimate for unexplored branches.

    Args:
        node: Current node to backpropagate from.
        tau: Temperature for softmax weighting.
        visited: Set of visited node ids to prevent cycles in DAG.
    """
    if visited is None:
        visited = set()

    node_id = id(node)
    if node_id in visited:
        return
    visited.add(node_id)

    if node.is_terminal or not node.is_instantiated:
        return

    # Recurse into children first (bottom-up)
    # for action, child in node.children.items():
    #     backpropagate_search(child, tau, visited)

    for action in node.explored_actions:
        child = node.children[action]
        backpropagate_search(child, tau, visited, binary_hex_targets=binary_hex_targets)

    explored = node.explored_actions
    if not explored:
        return

    prior = node.prior
    if prior is None:
        return

    # ── Compute P_exp and P_unexp ────────────────────────────────────────
    P_exp = sum(prior[a] for a in explored)
    P_exp = min(P_exp, 1.0)
    P_unexp = max(0.0, 1.0 - P_exp)

    # ── Derive softmax weights W over explored children ──────────────────
    # W = Softmax(-v(s') / τ) — negated because opponent's value is our loss
    child_values = np.array([node.children[a].v for a in explored], dtype=np.float64)
    W = search_action_weights(child_values, tau, binary_hex_targets)

    # ── Update prior for explored actions ────────────────────────────────
    for i, action in enumerate(explored):
        prior[action] = W[i] * P_exp

    # ── Compute bounded expectation E[v] ─────────────────────────────────
    # E[v] = Σ π(s'|s) · (-tanh(v(s'))) + P_unexp · tanh(v_net(s))
    E_v = 0.0
    E_target = 0.0
    for i, action in enumerate(explored):
        pi_sa = W[i] * P_exp
        child = node.children[action]
        E_v -= pi_sa * math.tanh(child.v)
        E_target -= pi_sa * math.tanh(child.v_target)

    # Unexplored mass uses the network's original value estimate
    E_v += P_unexp * math.tanh(node.v_net)
    E_target += P_unexp * math.tanh(node.z_net)
    node.v_target = safe_arctanh(E_target)

    # ── Invert to logit space ────────────────────────────────────────────
    node.v = safe_arctanh(E_v)


# ── Section S3: Batched Inference Coordinator ────────────────────────────────

@torch.no_grad()
def execute_simulation_batch(
    root: SearchNode,
    V: int,
    model: torch.nn.Module,
    transposition_table: Dict[int, SearchNode],
    tau: float = 1.0,
    terminal_logit: float = 10.0,
    device: str = "cpu",
    *,
    binary_hex_targets: bool = False,
    expansion_mix: float = 0.0,
    edge_counts: Optional[Dict[Tuple[int, int], int]] = None,
):
    """
    Section S3: Execute a single simulation batch.

    1. Route particles top-down (Phase 1)
    2. Separate terminal from active nodes in the eval queue
    3. Batch forward pass through the neural network
    4. Scatter outputs to nodes
    5. Backpropagate search values bottom-up (Phase 2)

    Args:
        root: Root search node.
        V: Number of particles.
        model: ProbZeroNet in eval mode.
        transposition_table: Global DAG transposition table.
        tau: Temperature for backpropagation.
        terminal_logit: Hardcoded logit magnitude for terminal states.
        device: Torch device string.
    """
    eval_queue: List[SearchNode] = []

    # 1. Top-down routing
    route_particles(root, V, transposition_table, eval_queue, tau, expansion_mix=expansion_mix, edge_counts=edge_counts)

    if not eval_queue:
        # All particles went to already-instantiated nodes
        # Still need to backpropagate
        backpropagate_search(root, tau, binary_hex_targets=binary_hex_targets)
        return

    # 2. Separate terminal and active nodes
    active_nodes: List[SearchNode] = []
    batch_encodings: List[np.ndarray] = []

    for node in eval_queue:
        if node.is_instantiated:
            # Already evaluated (transposition hit) — skip
            continue

        if node.is_terminal:
            # Terminal nodes: hardcoded logits, bypass GPU
            outcome = node.terminal_outcome  # +1 or -1 relative to current player
            logit = terminal_logit * outcome
            node.v = logit
            node.z = logit
            node.v_net = logit
            node.z_net = logit
            node.v_target = logit
            node.is_instantiated = True
            node.on_terminal_path = True
            node.visits = 1

            # Mark ancestors as on terminal path
            _propagate_terminal_flag(node)
        else:
            active_nodes.append(node)
            batch_encodings.append(node.state.encode())

    # 3. Synchronous GPU/CPU forward pass
    if active_nodes:
        batch_tensor = torch.tensor(
            np.stack(batch_encodings), dtype=torch.float32
        ).to(device)

        model.eval()
        policy_logits, value_logits, outcome_logits = model(batch_tensor)

        # Move back to CPU
        policy_logits = policy_logits.cpu().numpy()
        value_logits = value_logits.cpu().numpy().squeeze(-1)
        outcome_logits = outcome_logits.cpu().numpy().squeeze(-1)

        # 4. Scatter outputs to nodes
        for i, node in enumerate(active_nodes):
            node.v = float(value_logits[i])
            node.z_net = float(outcome_logits[i])
            node.z = node.z_net
            node.v_target = node.z_net
            node.v_net = float(value_logits[i])

            # Compute prior: softmax over LEGAL action logits only
            raw_logits = policy_logits[i]
            legal = node.legal_actions
            action_size = node.state.board_size ** 2

            # Mask illegal actions to -inf
            masked_logits = np.full(action_size, -1e9, dtype=np.float32)
            for a in legal:
                masked_logits[a] = raw_logits[a]

            node.prior = softmax(masked_logits)
            node.is_instantiated = True
            node.visits = 1
            for action in legal:
                child_state = node.state.apply(action)  # Ensure child states are cached
                h = child_state.hash()
                if h in transposition_table:
                    child_node = transposition_table[h]
                    if node not in child_node.parents:
                        child_node.parents.append(node)
                    node.children[action] = child_node
                else:
                    child_node = SearchNode(child_state)
                    child_node.parents.append(node)
                    transposition_table[h] = child_node
                    node.children[action] = child_node


    # 5. Bottom-up backpropagation
    backpropagate_search(root, tau, binary_hex_targets=binary_hex_targets)


def _propagate_terminal_flag(node: SearchNode):
    """Mark all ancestors of a terminal node as being on a terminal path."""
    for parent in node.parents:
        if not parent.on_terminal_path:
            parent.on_terminal_path = True
            _propagate_terminal_flag(parent)
