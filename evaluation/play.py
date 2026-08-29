"""
Human-vs-AI play for ProbZero.

Single-game, single-process implementation.

The AI keeps ONE persistent search DAG for the entire game instead of
rebuilding the tree every move.

The same tree is advanced after BOTH human and AI moves. If the newly
reached position exists but has not been instantiated yet, the normal
V=1 root initialization is performed before the configured search
batches.

No multiprocessing is used.
"""

import math
import os

import numpy as np
import torch

from config import Config
from hex.game import HexGame
from hex.game import HexState
from network.model import ProbZeroNet
from probzero.node import SearchNode
from probzero.search import (
    prepare_simulation_batch,
    apply_simulation_results,
    backpropagate_search,
    run_inference,
)


def load_model(model_path: str, config: Config, device: str):
    """Load a trained ProbZeroNet from a checkpoint."""
    print(f"Loading model from {model_path}...")

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False,
    )

    saved_config = checkpoint.get("config", config)

    model = ProbZeroNet(
        board_size=config.board_size,
        num_channels=saved_config.num_channels,
        num_res_blocks=saved_config.num_res_blocks,
        head_channels=saved_config.head_channels,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(
        f"Model loaded "
        f"(trained for {checkpoint.get('cycle', '?')} cycles)"
    )

    return model


def print_thinking(root: SearchNode, policy: np.ndarray, board_size: int):
    """Print the same detailed search information as the original CLI."""
    n = board_size
    explored = root.explored_actions

    if not explored:
        print("  (no explored moves)")
        return

    explored_sorted = sorted(
        explored,
        key=lambda a: policy[a],
        reverse=True,
    )

    print()
    print(
        "┌───────┬────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┐"
    )
    print(
        "│ Move  │ Visits │ NN Prior │ Search π │  v_net   │  v_srch  │  z_srch  │ Win Prob │"
    )
    print(
        "├───────┼────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┤"
    )

    for action in explored_sorted:
        r, c = divmod(action, n)
        child = root.children[action]

        nn_prior = (
            root.prior[action]
            if root.prior is not None
            else 0.0
        )

        search_pi = policy[action]
        v_net = child.v_net
        v_search = child.v
        z_search = child.z

        win_prob = 1.0 / (1.0 + math.exp(v_search))

        print(
            f"│ ({r},{c}) │ {child.visits:>6d} │ "
            f"{nn_prior:>8.4f} │ {search_pi:>8.4f} │ "
            f"{v_net:>+8.3f} │ {v_search:>+8.3f} │ "
            f"{z_search:>+8.3f} │ {win_prob:>7.1%} │"
        )

    print(
        "└───────┴────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘"
    )

    root_v = root.v
    root_z = root.z
    root_v_net = root.v_net
    root_win = 1.0 / (1.0 + math.exp(-root_v))

    print(
        f"  Root:  v_net={root_v_net:+.3f}  "
        f"v_search={root_v:+.3f}  "
        f"z_search={root_z:+.3f}  "
        f"win_prob={root_win:.1%}  "
        f"visits={root.visits}"
    )
    print()


def cmd_play(args):
    """Interactive human-vs-AI game with persistent AI search tree."""

    config = Config()
    config.board_size = args.board_size
    config.device = args.device
    config.num_particles = args.particles
    config.num_batches = args.batches

    device = config.resolve_device()
    show_thinking = args.show_thinking

    human_player = 0 if args.human_player == "X" else 1
    ai_player = 1 - human_player

    model = load_model(
        args.model,
        config,
        device,
    )

    game = HexGame(config.board_size)
    state = game.initial_state()
    n = config.board_size

    # One persistent AI search DAG for the whole game.
    transposition_table = {}
    root = SearchNode(state)
    transposition_table[state.hash()] = root

    print(f"\n{'=' * 60}")
    print(f"  Hex {n}×{n}")
    human_symbol = "X" if human_player == 0 else "O"
    ai_symbol = "O" if human_player == 0 else "X"

    print(
        f"You are {human_symbol}"
    )
    print(
        f"  AI is {ai_symbol}"
    )
    print(f"  Enter moves as 'row col' (0-indexed)")
    print(f"  Type 'quit' to exit")

    if show_thinking:
        print("  🔍 Thinking mode ON — AI analysis shown each move")

    print(f"{'=' * 60}\n")

    def run_ai_search_on_root(current_root: SearchNode):
        """
        Search the already-positioned root.

        If the root has never been evaluated, perform the same V=1
        initialization used by self-play, then perform exactly
        config.num_batches normal searches.
        """

        def simulation_batch(V: int):
            active_nodes, batch_encodings = prepare_simulation_batch(
                root=current_root,
                V=V,
                transposition_table=transposition_table,
                tau=config.temperature,
                terminal_logit=config.terminal_logit,
            )

            if batch_encodings:
                batch_array = np.stack(
                    batch_encodings,
                    axis=0,
                )
            else:
                batch_array = None

            if batch_array is not None:
                (
                    policy_logits,
                    value_logits,
                    outcome_logits,
                ) = run_inference(
                    model=model,
                    batch_array=batch_array,
                    device=device,
                )

            else:
                policy_logits = None
                value_logits = None
                outcome_logits = None

            if not active_nodes:
                backpropagate_search(
                    current_root,
                    config.temperature,
                )
                return

            apply_simulation_results(
                root=current_root,
                active_nodes=active_nodes,
                policy_logits=policy_logits,
                value_logits=value_logits,
                outcome_logits=outcome_logits,
                transposition_table=transposition_table,
                tau=config.temperature,
            )

        # Initialize an uninstantiated root before the normal budget.
        if not current_root.is_instantiated:
            simulation_batch(V=1)

        # Exactly the configured number of normal search batches.
        for _ in range(config.num_batches):
            simulation_batch(V=config.num_particles)

        return current_root.get_search_policy()

    def advance_root(
        old_root: SearchNode,
        action: int,
        new_state: HexState,
    ) -> SearchNode:
        """
        Advance this single persistent AI tree to the actual new state.

        Existence in the transposition table does NOT imply that the
        node is instantiated; is_instantiated remains the criterion
        for whether NN evaluation is needed.
        """

        if action in old_root.children:
            return old_root.children[action]

        h = new_state.hash()

        if h in transposition_table:
            child = transposition_table[h]
        else:
            child = SearchNode(new_state)
            transposition_table[h] = child

        if old_root not in child.parents:
            child.parents.append(old_root)

        old_root.children[action] = child

        return child

    while not state.is_terminal():

        print(state)
        print()

        if state.current_player == human_player:
            # Human turn.
            while True:
                try:
                    inp = input("Your move (row col): ").strip()

                    if inp.lower() == "quit":
                        print("Goodbye!")
                        return

                    parts = inp.split()

                    if len(parts) != 2:
                        print("  Enter two numbers: row col")
                        continue

                    r, c = int(parts[0]), int(parts[1])

                    if not (0 <= r < n and 0 <= c < n):
                        print(f"  Out of range. Use 0-{n - 1}")
                        continue

                    action = r * n + c

                    if action not in state.get_legal_actions():
                        print("  Cell is occupied!")
                        continue

                    break

                except ValueError:
                    print("  Invalid input. Enter two numbers.")

                except EOFError:
                    print("\nGoodbye!")
                    return

        else:
            # AI turn.
            print("AI is thinking...")

            policy = run_ai_search_on_root(root)

            if show_thinking:
                print_thinking(
                    root,
                    policy,
                    n,
                )

            # Original human-vs-AI behavior:
            # greedy action selection.
            action = int(np.argmax(policy))

            r, c = divmod(action, n)

            print(f"AI plays: {r} {c}")

        # Advance the real game.
        state = state.apply(action)

        # Advance the SAME persistent AI tree regardless of who made
        # the move.
        root = advance_root(
            old_root=root,
            action=action,
            new_state=state,
        )

    print(state)
    print()

    last_player = 1 - state.current_player

    if last_player == human_player:
        print("🎉 You win!")
    else:
        print("🤖 AI wins!")
