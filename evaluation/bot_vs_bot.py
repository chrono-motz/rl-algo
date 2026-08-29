"""
ProbZero Bot-vs-Bot evaluation.

Keeps bot-vs-bot logic separate from main.py.

Each game owns two independent search DAGs:
    model 0 -> root[0] + transposition_table[0]
    model 1 -> root[1] + transposition_table[1]

The neural networks remain in the coordinator/main process.
Workers own game state and search trees and communicate only through
multiprocessing queues.

Game ordering is identical to the previous implementation:
for each opening:
    Game A: Model 1=X, Model 2=O
    Game B: Model 2=X, Model 1=O

Total games = 2 * board_size^2.

Important:
- Bot-vs-bot action selection is greedy argmax, as before.
- Each model keeps its search tree across moves.
- If an opponent move is structurally present but not instantiated in
  a model's tree, the normal search initialization evaluates it with V=1
  before that model's normal num_batches search.
"""

import math
import os
import traceback
import multiprocessing as mp
from typing import Dict

import numpy as np
import torch

from config import Config
from hex.game import HexGame
from network.model import ProbZeroNet
from probzero.node import SearchNode
from probzero.search import (
    prepare_simulation_batch,
    apply_simulation_results,
    backpropagate_search,
    run_inference,
)


def _bot_vs_bot_worker(
    request_queue,
    result_queue,
    opening_action,
    player_to_model,
    config,
    game_number,
    total_games,
    verbose,
    show_thinking,
    m1_label,
    m2_label,
):
    """
    Run exactly one bot-vs-bot game.

    player_to_model:
        {0: 0, 1: 1} -> Model 1 is X, Model 2 is O
        {0: 1, 1: 0} -> Model 2 is X, Model 1 is O
    """

    try:
        n = config.board_size

        # ---------------------------------------------------------
        # Initial position: the opening move has already been played.
        # ---------------------------------------------------------
        game = HexGame(n)
        state = game.initial_state().apply(opening_action)

        # ---------------------------------------------------------
        # Two independent model-specific search DAGs.
        # ---------------------------------------------------------
        roots: Dict[int, SearchNode] = {}
        transposition_tables: Dict[int, Dict[int, SearchNode]] = {}

        for model_id in (0, 1):
            table: Dict[int, SearchNode] = {}

            root = SearchNode(state)
            table[state.hash()] = root

            roots[model_id] = root
            transposition_tables[model_id] = table

        # Preserve old move-count semantics:
        # the pre-played opening is not counted.
        move_count = 0

        if verbose:
            r_open, c_open = divmod(opening_action, n)

            if player_to_model == {0: 0, 1: 1}:
                game_label = (
                    f"Game {game_number}/{total_games}: "
                    f"{m1_label}(X) vs {m2_label}(O)  | "
                    f"opening=({r_open},{c_open})"
                )
            else:
                game_label = (
                    f"Game {game_number}/{total_games}: "
                    f"{m2_label}(X) vs {m1_label}(O)  | "
                    f"opening=({r_open},{c_open})"
                )

            print(f"\n  {'─' * 55}")
            print(f"  {game_label}")
            print(f"  {'─' * 55}")

        # ---------------------------------------------------------
        # Perform one search simulation batch for one model tree.
        #
        # IMPORTANT:
        # The tree itself remains in this worker. Only encoded states
        # are sent to the coordinator.
        # ---------------------------------------------------------
        def simulation_batch(model_id: int, root: SearchNode, V: int):
            table = transposition_tables[model_id]

            active_nodes, batch_encodings = prepare_simulation_batch(
                root=root,
                V=V,
                transposition_table=table,
                tau=config.temperature,
                terminal_logit=config.terminal_logit,
            )

            # Stack locally before crossing the process boundary.
            if batch_encodings:
                batch_array = np.stack(
                    batch_encodings,
                    axis=0,
                )
            else:
                batch_array = None

            # The coordinator routes this request to the appropriate model.
            request_queue.put(
                ("INFER", (model_id, batch_array))
            )

            predictions = result_queue.get()

            if not active_nodes:
                # Match the old behavior for batches where everything
                # was already instantiated / terminal.
                backpropagate_search(
                    root,
                    config.temperature,
                )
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
                transposition_table=table,
                tau=config.temperature,
            )

        # ---------------------------------------------------------
        # Advance a model's root after the real game takes `action`.
        #
        # transposition_table tells us whether the SearchNode object
        # already exists.
        #
        # is_instantiated tells us whether that node has actually
        # been evaluated by THIS model.
        # ---------------------------------------------------------
        def advance_tree(
            model_id: int,
            old_root: SearchNode,
            action: int,
            new_state,
        ) -> SearchNode:
            table = transposition_tables[model_id]

            # The edge was already explored in this tree.
            if action in old_root.children:
                return old_root.children[action]

            # Otherwise, the state may still exist somewhere in this
            # tree's transposition table.
            h = new_state.hash()

            if h in table:
                child = table[h]
            else:
                child = SearchNode(new_state)
                table[h] = child

            # Link the actual played edge.
            if old_root not in child.parents:
                child.parents.append(old_root)

            old_root.children[action] = child

            return child

        # ---------------------------------------------------------
        # Game loop
        # ---------------------------------------------------------
        while not state.is_terminal():

            current_player = state.current_player
            current_model_id = player_to_model[current_player]
            current_root = roots[current_model_id]

            # If the opponent just moved to a node that this model has
            # created structurally but never evaluated, initialize it
            # separately with V=1, matching the original self-play root
            # initialization.
            if not current_root.is_instantiated:
                simulation_batch(
                    current_model_id,
                    current_root,
                    V=1,
                )

            # Exact original normal search budget.
            for _ in range(config.num_batches):
                simulation_batch(
                    current_model_id,
                    current_root,
                    V=config.num_particles,
                )

            # -----------------------------------------------------
            # Same greedy selection as old bot-vs-bot:
            # argmax, not stochastic sampling.
            # -----------------------------------------------------
            policy = current_root.get_search_policy()

            legal = current_root.legal_actions
            possible_actions = current_root.explored_actions

            if not legal:
                break

            legal_policy = np.zeros_like(policy)

            for action in possible_actions:
                legal_policy[action] = policy[action]

            total = legal_policy.sum()

            if total > 0:
                legal_policy /= total
            else:
                for action in legal:
                    legal_policy[action] = 1.0 / len(legal)

            action = int(np.argmax(legal_policy))

            r, c = divmod(action, n)

            move_count += 1

            if show_thinking:
                player_sym = "X" if current_player == 0 else "O"
                model_label = (
                    m1_label
                    if current_model_id == 0
                    else m2_label
                )

                print(
                    f"\n  [{player_sym} ({model_label}) — "
                    f"move {move_count}]"
                )
                print(state)

                # Local print helper is deliberately kept outside this
                # module's search logic; caller can add it if desired.
            elif verbose:
                player_sym = "X" if current_player == 0 else "O"
                model_label = (
                    m1_label
                    if current_model_id == 0
                    else m2_label
                )

                print(
                    f"  Move {move_count}: "
                    f"{player_sym} ({model_label}) "
                    f"plays ({r},{c})"
                )

            # Real game advances exactly once.
            state = state.apply(action)

            # Both model-specific trees follow the real game.
            for model_id in (0, 1):
                roots[model_id] = advance_tree(
                    model_id=model_id,
                    old_root=roots[model_id],
                    action=action,
                    new_state=state,
                )

        # ---------------------------------------------------------
        # Same winner semantics as the old implementation.
        # ---------------------------------------------------------
        winner_player = 1 - state.current_player
        winner_model = player_to_model[winner_player]

        request_queue.put(
            (
                "DONE",
                {
                    "game_number": game_number,
                    "winner_model": winner_model,
                    "move_count": move_count,
                },
            )
        )

    except Exception:
        request_queue.put(
            (
                "ERROR",
                traceback.format_exc(),
            )
        )
        raise


def cmd_bot_vs_bot(args, print_thinking_fn=None):
    """
    Run the complete opening-based bot-vs-bot evaluation.

    `main.py` can import this function and call:
        cmd_bot_vs_bot(args)

    `print_thinking_fn` is optional. If supplied, it can be used to
    provide the existing main.py print_thinking helper.
    """

    config = Config()
    config.board_size = args.board_size
    config.device = args.device
    config.num_particles = args.particles
    config.num_batches = args.batches

    device = config.resolve_device()

    verbose = args.verbose or args.show_thinking
    show_thinking = args.show_thinking

    n = config.board_size

    model1 = _load_model(
        args.model1,
        config,
        device,
    )

    model2 = _load_model(
        args.model2,
        config,
        device,
    )

    m1_label = os.path.basename(args.model1)
    m2_label = os.path.basename(args.model2)

    num_openings = n * n
    total_games = 2 * num_openings

    num_workers = min(
        os.cpu_count() or 1,
        total_games,
    )

    print(f"\n{'=' * 60}")
    print(f"  Model 1: {m1_label}")
    print(f"  Model 2: {m2_label}")
    print(f"  Board:   {n}×{n} Hex")
    print(
        f"  Method:  Opening-based "
        f"(N²={num_openings} openings × 2 sides)"
    )
    print(f"  Total:   {total_games} games")
    print(f"  Workers: {num_workers}")
    print(
        f"  Search:  V={config.num_particles}, "
        f"B={config.num_batches}"
    )
    print(f"  Select:  greedy (argmax)")
    print(f"{'=' * 60}")

    ctx = mp.get_context("spawn")

    # Exact same game ordering as the old implementation.
    game_specs = []
    game_number = 0

    for opening_action in range(num_openings):

        game_number += 1
        game_specs.append(
            (
                game_number,
                opening_action,
                {0: 0, 1: 1},
            )
        )

        game_number += 1
        game_specs.append(
            (
                game_number,
                opening_action,
                {0: 1, 1: 0},
            )
        )

    m1_wins = 0
    m2_wins = 0
    all_lengths = []

    # -------------------------------------------------------------
    # Waves: never replace a finished game inside a wave.
    # -------------------------------------------------------------
    for wave_start in range(0, total_games, num_workers):

        wave_specs = game_specs[
            wave_start:wave_start + num_workers
        ]

        wave_size = len(wave_specs)

        print(
            f"\nStarting wave: games "
            f"{wave_specs[0][0]}-{wave_specs[-1][0]}"
        )

        request_queues = [
            ctx.Queue()
            for _ in range(wave_size)
        ]

        result_queues = [
            ctx.Queue()
            for _ in range(wave_size)
        ]

        workers = []

        for worker_id, (
            game_number,
            opening_action,
            player_to_model,
        ) in enumerate(wave_specs):

            p = ctx.Process(
                target=_bot_vs_bot_worker,
                args=(
                    request_queues[worker_id],
                    result_queues[worker_id],
                    opening_action,
                    player_to_model,
                    config,
                    game_number,
                    total_games,
                    verbose,
                    show_thinking,
                    m1_label,
                    m2_label,
                ),
            )

            p.start()
            workers.append(p)

        active_workers = set(range(wave_size))

        try:

            while active_workers:

                # Barrier: one message from every active game.
                messages = {}

                for worker_id in list(active_workers):
                    messages[worker_id] = (
                        request_queues[worker_id].get()
                    )

                model_requests = {
                    0: [],
                    1: [],
                }

                next_active_workers = set(
                    active_workers
                )

                for worker_id, message in messages.items():

                    message_type = message[0]
                    payload = message[1]

                    if message_type == "INFER":

                        model_id, batch_array = payload

                        model_requests[model_id].append(
                            (
                                worker_id,
                                batch_array,
                            )
                        )

                    elif message_type == "DONE":

                        winner_model = payload["winner_model"]
                        move_count = payload["move_count"]

                        all_lengths.append(move_count)

                        if winner_model == 0:
                            m1_wins += 1
                        else:
                            m2_wins += 1

                        next_active_workers.remove(worker_id)

                    elif message_type == "ERROR":

                        raise RuntimeError(
                            f"Bot-vs-bot worker {worker_id} failed:\n"
                            f"{payload}"
                        )

                    else:

                        raise RuntimeError(
                            f"Unknown worker message type: "
                            f"{message_type!r}"
                        )

                # -------------------------------------------------
                # One GPU batch per model.
                # -------------------------------------------------
                model_outputs = {}

                for model_id in (0, 1):

                    requests = model_requests[model_id]

                    worker_batches = []
                    worker_slices = {}

                    cursor = 0

                    for worker_id, batch_array in requests:

                        if batch_array is None:
                            worker_slices[worker_id] = (
                                cursor,
                                cursor,
                            )
                            continue

                        start = cursor

                        worker_batches.append(batch_array)

                        cursor += batch_array.shape[0]

                        end = cursor

                        worker_slices[worker_id] = (
                            start,
                            end,
                        )

                    if worker_batches:

                        combined_batch = np.concatenate(
                            worker_batches,
                            axis=0,
                        )

                        model = (
                            model1
                            if model_id == 0
                            else model2
                        )

                        predictions = run_inference(
                            model=model,
                            batch_array=combined_batch,
                            device=device,
                        )

                    else:
                        predictions = None

                    model_outputs[model_id] = (
                        predictions,
                        worker_slices,
                    )

                # -------------------------------------------------
                # Scatter predictions back to each worker.
                # -------------------------------------------------
                for model_id in (0, 1):

                    predictions, worker_slices = (
                        model_outputs[model_id]
                    )

                    for worker_id, batch_array in (
                        model_requests[model_id]
                    ):

                        start, end = worker_slices[
                            worker_id
                        ]

                        if start == end:
                            result_queues[
                                worker_id
                            ].put(None)
                            continue

                        (
                            policy_logits,
                            value_logits,
                            outcome_logits,
                        ) = predictions

                        result_queues[
                            worker_id
                        ].put(
                            (
                                policy_logits[start:end],
                                value_logits[start:end],
                                outcome_logits[start:end],
                            )
                        )

                active_workers = next_active_workers

        finally:

            for p in workers:
                if p.is_alive():
                    p.terminate()

            for p in workers:
                p.join()

            for q in request_queues:
                q.close()

            for q in result_queues:
                q.close()

    # -------------------------------------------------------------
    # Same final accounting/report as old implementation.
    # -------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print(
        f"  RESULTS: {total_games} games on "
        f"{n}×{n} Hex"
    )
    print(
        f"  ({num_openings} openings × 2 sides)"
    )
    print(f"{'=' * 60}")
    print(
        f"  {m1_label:>30s}:  "
        f"{m1_wins:>3d} wins  "
        f"({m1_wins / total_games:>6.1%})"
    )
    print(
        f"  {m2_label:>30s}:  "
        f"{m2_wins:>3d} wins  "
        f"({m2_wins / total_games:>6.1%})"
    )
    print(
        f"  Avg game length: "
        f"{np.mean(all_lengths):.1f} moves"
    )
    print(f"{'=' * 60}\n")


def _load_model(model_path: str, config: Config, device: str):
    """
    Local copy of main.py's load_model() so this module is self-contained.
    """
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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        f"Model loaded "
        f"(trained for {checkpoint.get('cycle', '?')} cycles)"
    )

    return model
