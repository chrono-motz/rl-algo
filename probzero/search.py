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
        return

    vol = 0

    # ── Terminal: no children to route to ────────────────────────────────
    if node.is_terminal:
        node.visits += V
        return V

    # ── Uninstantiated: queue for neural network evaluation ──────────────
    #only for root
    if not node.is_instantiated:
        # Don't add duplicates to the eval queue
        # The node will be evaluated when the batch runs
        if node not in eval_queue:
            eval_queue.append(node)
        return

    # ── Build probability distribution for routing ───────────────────────
    explored = node.explored_actions
    unexplored = node.unexplored_actions

    if not explored and not unexplored:
        # No legal moves (shouldn't happen in Hex, but defensive)
        return

    # Bucket aggregation: sum of priors over unexplored actions
    prior = node.prior
    if prior is None:
        return

    P_bucket = sum(prior[a] for a in unexplored) if unexplored else 0.0

    # Build distribution D = {prior[a] for a in explored} ∪ {P_bucket}
    # Order: explored actions first, then bucket
    dist_actions = explored.copy()
    dist_probs = [prior[a] for a in explored]

    # child_values = [-node.children[a].v for a in explored]
    # dist_probs = softmax(np.array(child_values, dtype=np.float64) / max(tau, 1e-8)) * sum(prior[a] for a in explored)

    # dist_probs = dist_probs.tolist()
    dist_probs.append(P_bucket)

    # if P_bucket > 0:
    #     dist_probs.append(P_bucket)
    # elif not explored:
    #     # All actions explored, no bucket needed, but we should have explored
    #     return

    dist_probs = np.array(dist_probs, dtype=np.float64)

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
    for i, action in enumerate(dist_actions):
        if assignments[i] > 0:
            V_explored[action] = int(assignments[i])

    V_bucket = int(assignments[-1])

    # ── Route particles to explored children ─────────────────────────────
    for action, v_count in V_explored.items():
        if v_count > 0 and action in node.children:
            vol += route_particles(
                node.children[action], v_count,
                transposition_table, eval_queue, tau
            )

    # ── Expand from unexplored bucket ────────────────────────────────────
    if V_bucket > 0 and unexplored:
        # Sort unexplored by prior descending
        sorted_unexplored = sorted(unexplored, key=lambda a: prior[a], reverse=True)

        # Pop the top V_bucket actions
        to_expand = sorted_unexplored[:V_bucket]

        vol += len(to_expand)

        for action in to_expand:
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

def backpropagate_search(
    node: SearchNode,
    tau: float = 1.0,
    visited: Optional[Set[int]] = None,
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
        backpropagate_search(child, tau, visited)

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
    weight_logits = -child_values / max(tau, 1e-8)
    W = softmax(weight_logits)

    # ── Update prior for explored actions ────────────────────────────────
    for i, action in enumerate(explored):
        prior[action] = W[i] * P_exp

    # ── Compute bounded expectation E[v] ─────────────────────────────────
    # E[v] = Σ π(s'|s) · (-tanh(v(s'))) + P_unexp · tanh(v_net(s))
    E_v = 0.0
    for i, action in enumerate(explored):
        pi_sa = W[i] * P_exp
        E_v += pi_sa * (-math.tanh(node.children[action].v))

    # Unexplored mass uses the network's original value estimate
    E_v += P_unexp * math.tanh(node.v_net)

    # ── Invert to logit space ────────────────────────────────────────────
    node.v = safe_arctanh(E_v)


# ── Section S3: Batched Inference Coordinator ────────────────────────────────

def prepare_simulation_batch(
    root: SearchNode,
    V: int,
    transposition_table: Dict[int, SearchNode],
    tau: float = 1.0,
    terminal_logit: float = 10.0,
) -> Tuple[
    List[SearchNode],
    List[np.ndarray],
]:
    """
    CPU-side Phase 1 of a simulation batch.

    1. Route particles through the search DAG.
    2. Handle terminal nodes locally.
    3. Collect active, uninstantiated nodes requiring NN inference.

    Returns:
        active_nodes:
            SearchNode objects that need neural-network evaluation.

        batch_encodings:
            Encoded states corresponding 1-to-1 with active_nodes.

    Important:
        active_nodes stay inside the worker/process that owns the DAG.
        Only batch_encodings need to cross a process boundary later.
    """

    eval_queue: List[SearchNode] = []

    # 1. Route particles through the DAG.
    route_particles(
        root,
        V,
        transposition_table,
        eval_queue,
        tau,
    )

    active_nodes: List[SearchNode] = []
    batch_encodings: List[np.ndarray] = []

    # 2. Handle terminal nodes and collect NN-dependent nodes.
    for node in eval_queue:

        # Already instantiated somewhere else in this same simulation.
        if node.is_instantiated:
            continue

        if node.is_terminal:
            # Terminal nodes do not need the neural network.
            outcome = node.terminal_outcome
            logit = terminal_logit * outcome

            node.v = logit
            node.z = logit
            node.v_net = logit
            node.is_instantiated = True
            node.on_terminal_path = True
            node.visits = 1

            _propagate_terminal_flag(node)

        else:
            # These are the nodes that actually need GPU inference.
            active_nodes.append(node)
            batch_encodings.append(node.state.encode())

    return active_nodes, batch_encodings

def apply_simulation_results(
    root: SearchNode,
    active_nodes: List[SearchNode],
    policy_logits: np.ndarray,
    value_logits: np.ndarray,
    outcome_logits: np.ndarray,
    transposition_table: Dict[int, SearchNode],
    tau: float = 1.0,
):
    """
    CPU-side Phase 2 of a simulation batch.

    Takes neural-network outputs and:
    1. Scatters them into the corresponding SearchNodes.
    2. Expands their children / updates the transposition table.
    3. Backpropagates search values.

    active_nodes[i] corresponds to:
        policy_logits[i]
        value_logits[i]
        outcome_logits[i]
    """

    # 1. Scatter NN outputs back into the corresponding nodes.
    for i, node in enumerate(active_nodes):

        node.v = float(value_logits[i])
        node.z = float(outcome_logits[i])
        node.v_net = float(value_logits[i])

        # Compute prior over LEGAL actions only.
        raw_logits = policy_logits[i]

        legal = node.legal_actions
        action_size = node.state.board_size ** 2

        masked_logits = np.full(
            action_size,
            -1e9,
            dtype=np.float32,
        )

        for action in legal:
            masked_logits[action] = raw_logits[action]

        node.prior = softmax(masked_logits)

        node.is_instantiated = True
        node.visits = 1

        # Expand children and handle transpositions.
        for action in legal:

            child_state = node.state.apply(action)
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

    # 2. Bottom-up search-value propagation.
    backpropagate_search(root, tau)

@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    batch_array: np.ndarray,
    device: str,
):
    """
    Run neural-network inference on an already-stacked batch.

    batch_array shape:
        (B, C, N, N)
    """

    batch_tensor = torch.as_tensor(
        batch_array,
        dtype=torch.float32,
        device=device,
    )

    model.eval()

    policy_logits, value_logits, outcome_logits = model(batch_tensor)

    return (
        policy_logits.cpu().numpy(),
        value_logits.cpu().numpy().squeeze(-1),
        outcome_logits.cpu().numpy().squeeze(-1),
    )

@torch.no_grad()
def execute_simulation_batch(
    root: SearchNode,
    V: int,
    model: torch.nn.Module,
    transposition_table: Dict[int, SearchNode],
    tau: float = 1.0,
    terminal_logit: float = 10.0,
    device: str = "cpu",
):
    """
    Single-process version using the new prepare/inference/apply split.
    """

    active_nodes, batch_encodings = prepare_simulation_batch(
        root=root,
        V=V,
        transposition_table=transposition_table,
        tau=tau,
        terminal_logit=terminal_logit,
    )

    if not active_nodes:
        # Nothing required NN inference.
        backpropagate_search(root, tau)
        return

    (policy_logits,value_logits,outcome_logits,) = run_inference(
        model=model,
        batch_encodings=batch_encodings,
        device=device,
    )

    apply_simulation_results(
        root=root,
        active_nodes=active_nodes,
        policy_logits=policy_logits,
        value_logits=value_logits,
        outcome_logits=outcome_logits,
        transposition_table=transposition_table,
        tau=tau,
    )

def _propagate_terminal_flag(node: SearchNode):
    """Mark all ancestors of a terminal node as being on a terminal path."""
    for parent in node.parents:
        if not parent.on_terminal_path:
            parent.on_terminal_path = True
            _propagate_terminal_flag(parent)
