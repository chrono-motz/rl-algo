"""
Search tree node for ProbZero.

Supports DAG structure via transposition table (multiple parents).
Stores search-updated value and outcome logits, neural network priors,
and visit counts for training target extraction.
"""

import numpy as np
from typing import Dict, List, Optional, Set, TYPE_CHECKING

if TYPE_CHECKING:
    from hex.game import HexState


class SearchNode:
    """
    A node in the ProbZero search DAG.

    Attributes:
        state:            The HexState at this node.
        v:                Search-updated value logit (for guiding search).
        z:                Search-updated outcome target logit (for training).
        v_net:            Raw network value logit.
        z_net:            Raw network outcome logit.
        v_target:         Value training logit backed up from outcome predictions.
        prior:            Full prior π(a|s) from softmax(p_net), shape (action_size,).
        children:         Dict mapping action → child SearchNode (explored actions).
        parents:          List of parent SearchNodes (DAG support).
        visits:           Total visit count (for sample weighting).
        is_instantiated:  Whether the neural network has evaluated this node.
        on_terminal_path: Whether this node lies on a path to a terminal state.
        is_terminal:      Whether this is a terminal game state.
        terminal_outcome: The outcome at a terminal state (+1 or -1), or None.
    """

    __slots__ = [
        'state', 'v', 'z', 'v_net', 'z_net', 'v_target', 'prior', 'children', 'parents',
        'visits', 'is_instantiated', 'on_terminal_path', 'is_terminal',
        'terminal_outcome', '_legal_actions', '_legal_mask',
    ]

    def __init__(self, state: 'HexState'):
        self.state = state
        self.v: float = 0.0
        self.z: float = 0.0
        self.v_net: float = 0.0
        self.z_net: float = 0.0
        self.v_target: float = 0.0
        self.prior: Optional[np.ndarray] = None  # Set after NN eval

        self.children: Dict[int, 'SearchNode'] = {}
        self.parents: List['SearchNode'] = []

        self.visits: int = 0
        self.is_instantiated: bool = False
        self.on_terminal_path: bool = False

        # Terminal state info
        self.is_terminal: bool = state.is_terminal()
        self.terminal_outcome: Optional[int] = (
            state.get_outcome() if self.is_terminal else None
        )

        # Cache legal actions
        self._legal_actions: Optional[List[int]] = None
        self._legal_mask: Optional[np.ndarray] = None

    @property
    def legal_actions(self) -> List[int]:
        """Cached list of legal actions from this state."""
        if self._legal_actions is None:
            self._legal_actions = self.state.get_legal_actions()
        return self._legal_actions

    @property
    def legal_mask(self) -> np.ndarray:
        """Boolean mask of legal actions, shape (action_size,)."""
        if self._legal_mask is None:
            action_size = self.state.board_size ** 2
            self._legal_mask = np.zeros(action_size, dtype=np.float32)
            for a in self.legal_actions:
                self._legal_mask[a] = 1.0
        return self._legal_mask

    @property
    def explored_actions(self) -> List[int]:
        """Actions that have instantiated child nodes."""
        return [key for key, child in self.children.items() if child.is_instantiated]

    @property
    def unexplored_actions(self) -> List[int]:
        """Legal actions that have NOT been explored yet."""
        return [key for key, child in self.children.items() if not child.is_instantiated]

    def get_search_policy(self) -> np.ndarray:
        """
        Return the current search policy π(a|s) over all actions.

        For explored actions, uses the search-updated prior.
        For unexplored actions, uses the original neural network prior.
        Zeros out illegal actions.
        """
        if self.prior is None:
            # Not yet evaluated — return uniform over legal actions
            action_size = self.state.board_size ** 2
            policy = np.zeros(action_size, dtype=np.float32)
            legal = self.legal_actions
            if legal:
                policy[legal] = 1.0 / len(legal)
            return policy

        # Start from the prior; search-updated priors for explored children
        # are already written back during backpropagation
        return self.prior.copy()

    def __repr__(self) -> str:
        return (
            f"SearchNode(visits={self.visits}, v={self.v:.3f}, z={self.z:.3f}, "
            f"inst={self.is_instantiated}, children={len(self.explored_actions)}, "
            f"terminal={self.is_terminal})"
        )
