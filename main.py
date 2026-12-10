"""
ProbZero for Hex — Entry Point.

Run python main.py --help for training, interactive play, and paired evaluation.
"""

import argparse
import math
import sys
import os
import platform
import json
import time
from pathlib import Path
import numpy as np
import torch

from config import Config
from training.self_play import self_play_trajectory
from training.parallel import ParallelTrainingLoop
from hex.game import HexGame, HexState
from network.model import ProbZeroNet
from training.trainer import SynchronousTrainingLoop
from probzero.node import SearchNode
from probzero.search import execute_simulation_batch


# ── Shared Helpers ───────────────────────────────────────────────────────────

def load_model(model_path: str, config: Config, device: str):
    """Load a trained ProbZeroNet from a checkpoint file."""
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    saved_config = checkpoint.get('config', config)
    model = ProbZeroNet(
        board_size=config.board_size,
        num_channels=saved_config.num_channels,
        num_res_blocks=saved_config.num_res_blocks,
        head_channels=saved_config.head_channels,
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded (trained for {checkpoint.get('cycle', '?')} cycles)")
    return model


def run_ai_search(state: HexState, model, config: Config, device: str):
    """
    Run ProbZero search on a given state and return the root node + search policy.

    Returns:
        (root, policy): evaluated root and search policy over all actions.
    """
    transposition_table = {}
    root = SearchNode(state)
    transposition_table[state.hash()] = root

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
        )

    policy = root.get_search_policy()
    return root, policy


def print_thinking(root: SearchNode, policy: np.ndarray, board_size: int):
    """
    Print a detailed table of the AI's analysis for every explored move.

    Shows: move coordinates, visits, network prior, search policy,
    network value (v_net), search value (v), search outcome (z),
    and win probability interpretations.
    """
    n = board_size
    explored = root.explored_actions
    if not explored:
        print("  (no explored moves)")
        return

    # Sort by search policy (descending)
    explored_sorted = sorted(explored, key=lambda a: policy[a], reverse=True)

    # Header
    print()
    print("┌───────┬────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┐")
    print("│ Move  │ Visits │ NN Prior │ Search π │  v_net   │  v_srch  │  z_srch  │ Win Prob │")
    print("├───────┼────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┤")

    for action in explored_sorted:
        r, c = divmod(action, n)
        child = root.children[action]

        nn_prior = root.prior[action] if root.prior is not None else 0.0
        search_pi = policy[action]
        v_net = child.v_net     # Raw network value logit for child
        v_search = child.v      # Search-updated value logit for child
        z_search = child.z      # Search-updated outcome logit for child

        # Win probability from the PARENT's perspective:
        # child.v is from child's perspective (opponent), so negate and sigmoid
        # to get parent's win probability for choosing this move
        win_prob = 1.0 / (1.0 + math.exp(v_search))  # sigmoid(-v) = 1/(1+exp(v))

        print(f"│ ({r},{c}) │ {child.visits:>6d} │ {nn_prior:>8.4f} │ {search_pi:>8.4f} │ "
              f"{v_net:>+8.3f} │ {v_search:>+8.3f} │ {z_search:>+8.3f} │ {win_prob:>7.1%} │")

    print("└───────┴────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘")

    # Root summary
    root_v = root.v
    root_z = root.z
    root_v_net = root.v_net
    root_win = 1.0 / (1.0 + math.exp(-root_v))  # sigmoid(v) for root's own perspective
    print(f"  Root:  v_net={root_v_net:+.3f}  v_search={root_v:+.3f}  "
          f"z_search={root_z:+.3f}  win_prob={root_win:.1%}  "
          f"visits={root.visits}")
    print()


# ── Argument Parsing ─────────────────────────────────────────────────────────

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="ProbZero Stochastic Search for NxN Hex",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # ── Train command ────────────────────────────────────────────────────
    train_parser = subparsers.add_parser("train", help="Run training loop")
    train_parser.add_argument("--board-size", "-n", type=int, default=5,
                              help="Board size N for NxN Hex (default: 5)")
    train_parser.add_argument("--cycles", type=int, default=50,
                              help="Number of training cycles (default: 50)")
    train_parser.add_argument("--games", type=int, default=20,
                              help="Self-play games per cycle (default: 20)")
    train_parser.add_argument("--particles", type=int, default=64,
                              help="Particles per simulation batch (default: 64)")
    train_parser.add_argument("--batches", type=int, default=8,
                              help="Simulation batches per move (default: 8)")
    train_parser.add_argument("--lr", type=float, default=1e-3,
                              help="Learning rate (default: 1e-3)")
    train_parser.add_argument("--channels", type=int, default=64,
                              help="Network channels (default: 64)")
    train_parser.add_argument("--res-blocks", type=int, default=4,
                              help="Residual blocks (default: 4)")
    train_parser.add_argument("--head-channels", type=int, default=Config.head_channels,
                              help="Channels in each prediction head (default: 32)")
    train_parser.add_argument("--device", type=str, default="auto",
                              help="Device: auto/cuda/cpu (default: auto)")
    train_parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                              help="Checkpoint directory (default: checkpoints)")
    train_parser.add_argument("--no-buffer", action="store_true", default=False,
                              help="Disable replay buffer; train only on each cycle's fresh data")
    train_parser.add_argument("--buffer-size", type=int, default=100_000,
                              help="Replay buffer capacity (default: 100000)")
    train_parser.add_argument("--batch-size", type=int, default=256,
                              help="Training minibatch size (default: 256)")
    train_parser.add_argument("--balance-batch-weights", action="store_true",
                              help="Balance total visit weight across training minibatches")

    train_parser.add_argument("--inference-games", type=int, default=0,
                              help="Batch leaves across this many concurrent games on one model (0: sequential)")
    train_parser.add_argument("--multi-worker", action="store_true",
                              help="Run parallel self-play workers in one PBS GPU job")
    train_parser.add_argument("--single-node", action="store_true",
                              help="Explicitly select the original synchronous training loop")
    train_parser.add_argument("--workers", "--num-workers", dest="workers", type=int, default=16,
                              help="Number of self-play worker processes in multi-worker mode (default: 16)")
    train_parser.add_argument("--gpu-id", type=int, default=0,
                              help="GPU index to expose to all self-play/training processes (default: 0)")
    train_parser.add_argument("--checkpoint-every", type=int, default=10,
                              help="Archive a model checkpoint every N cycles (default: 10)")
    train_parser.add_argument("--store-cycle-data", action="store_true", default=False,
                              help="Keep worker datasets after successful training")
    train_parser.add_argument("--no-store-cycle-data", action="store_true", default=False,
                              help="Delete worker datasets after successful training")
    train_parser.add_argument("--cycle-data-dir", type=str, default="cycle_data",
                              help="Directory for per-cycle worker datasets")
    train_parser.add_argument("--worker-log-dir", type=str, default="worker_logs",
                              help="Directory for per-worker logs")
    train_parser.add_argument("--resume", action="store_true", default=False,
                              help="Resume from checkpoint_dir/model_latest.pt")
    train_parser.add_argument("--seed", type=int, default=12345,
                              help="Base random seed (default: 12345)")

    # Internal worker command used by --multi-worker.
    worker_parser = subparsers.add_parser(
        "self-play-worker",
        help=argparse.SUPPRESS,
    )
    worker_parser.add_argument("--board-size", "-n", type=int, default=5)
    worker_parser.add_argument("--model", "-m", type=str, required=True)
    worker_parser.add_argument("--output", type=str, required=True)
    worker_parser.add_argument("--particles", type=int, default=64)
    worker_parser.add_argument("--batches", type=int, default=8)
    worker_parser.add_argument("--device", type=str, default="cuda")
    worker_parser.add_argument("--channels", type=int, default=64)
    worker_parser.add_argument("--res-blocks", type=int, default=4)
    worker_parser.add_argument("--head-channels", type=int, default=Config.head_channels)
    worker_parser.add_argument("--seed", type=int, default=12345)
    worker_parser.add_argument("--gpu-id", type=int, default=0)
    worker_parser.add_argument("--worker-id", type=int, default=0)
    worker_parser.add_argument("--cycle", type=int, default=0)

    # ── Play command ─────────────────────────────────────────────────────
    play_parser = subparsers.add_parser("play", help="Play against trained model")
    play_parser.add_argument("--board-size", "-n", type=int, default=5,
                             help="Board size N (default: 5)")
    play_parser.add_argument("--model", "-m", type=str, required=True,
                             help="Path to model checkpoint")
    play_parser.add_argument("--particles", type=int, default=128,
                             help="Particles for search (default: 128)")
    play_parser.add_argument("--batches", type=int, default=16,
                             help="Simulation batches per move (default: 16)")
    play_parser.add_argument("--device", type=str, default="auto",
                             help="Device: auto/cuda/cpu (default: auto)")
    play_parser.add_argument("--show-thinking", "-t", action="store_true", default=False,
                             help="Show detailed analysis of AI's move evaluation")

    # ── Bot-vs-Bot command ───────────────────────────────────────────────
    bvb_parser = subparsers.add_parser("bot-vs-bot",
                                       help="Pit two models against each other")
    bvb_parser.add_argument("--board-size", "-n", type=int, default=5,
                            help="Board size N (default: 5)")
    bvb_parser.add_argument("--model1", type=str, required=True,
                            help="Checkpoint for Model 1")
    bvb_parser.add_argument("--model2", type=str, required=True,
                            help="Checkpoint for Model 2")
    bvb_parser.add_argument("--particles", type=int, default=128,
                            help="Particles for search (default: 128)")
    bvb_parser.add_argument("--batches", type=int, default=16,
                            help="Simulation batches per move (default: 16)")
    bvb_parser.add_argument("--device", type=str, default="auto",
                            help="Device: auto/cuda/cpu (default: auto)")
    bvb_parser.add_argument("--verbose", "-v", action="store_true", default=False,
                            help="Show board state after each move")
    bvb_parser.add_argument("--show-thinking", "-t", action="store_true", default=False,
                            help="Show detailed analysis for each move (implies --verbose)")
    bvb_parser.add_argument("--parallel", action="store_true", default=False,
                            help="Run BvB games as independent processes")
    bvb_parser.add_argument("--workers", type=int, default=16,
                            help="Maximum simultaneous BvB game processes")
    bvb_parser.add_argument("--gpu-id", type=int, default=0,
                            help="GPU exposed to all BvB game processes")
    bvb_parser.add_argument("--output-dir", type=str, default="bvb_results",
                            help="Per-matchup BvB result directory")

    # Internal BvB worker command.
    bvb_worker_parser = subparsers.add_parser("bot-vs-bot-worker", help=argparse.SUPPRESS)
    bvb_worker_parser.add_argument("--board-size", "-n", type=int, default=5)
    bvb_worker_parser.add_argument("--model1", type=str, required=True)
    bvb_worker_parser.add_argument("--model2", type=str, required=True)
    bvb_worker_parser.add_argument("--particles", type=int, default=128)
    bvb_worker_parser.add_argument("--batches", type=int, default=16)
    bvb_worker_parser.add_argument("--device", type=str, default="cuda")
    bvb_worker_parser.add_argument("--gpu-id", type=int, default=0)
    bvb_worker_parser.add_argument("--opening-action", type=int, required=True)
    bvb_worker_parser.add_argument("--game-num", type=int, required=True)
    bvb_worker_parser.add_argument("--model-x", type=int, choices=[1,2], required=True)
    bvb_worker_parser.add_argument("--model-o", type=int, choices=[1,2], required=True)
    bvb_worker_parser.add_argument("--output", type=str, required=True)

    for training_parser in (train_parser, worker_parser):
        training_parser.add_argument("--outcome-value-bootstrap", action="store_true",
                                     help="Train the value head on backups seeded by outcome predictions")
        training_parser.add_argument("--explored-policy-targets", action="store_true",
                                     help="Supervise policy only on explored moves at nodes with explored children")
    train_parser.add_argument("--normalize-outcome-weights", action="store_true",
                              help="Normalize outcome loss by the weight of terminal-path samples")
    for search_parser in (train_parser, worker_parser, play_parser, bvb_parser, bvb_worker_parser):
        search_parser.add_argument("--binary-hex-targets", action="store_true",
                                   help="Use binary unique-winner search weights and consistent training logits")

    return parser.parse_args()


def build_config(args) -> Config:
    """Build a Config from parsed arguments while preserving existing CLI fields."""
    config = Config()
    config.board_size = args.board_size
    config.device = args.device
    config.binary_hex_targets = args.binary_hex_targets
    if args.command in ("train", "self-play-worker"):
        config.outcome_value_bootstrap = args.outcome_value_bootstrap
        config.explored_policy_targets = args.explored_policy_targets

    if args.command == "train":
        config.num_cycles = args.cycles
        config.games_per_cycle = args.games
        config.num_particles = args.particles
        config.num_batches = args.batches
        config.learning_rate = args.lr
        config.num_channels = args.channels
        config.num_res_blocks = args.res_blocks
        config.head_channels = args.head_channels
        config.checkpoint_dir = args.checkpoint_dir
        config.use_replay_buffer = not args.no_buffer
        config.replay_buffer_size = args.buffer_size
        config.batch_size = args.batch_size
        config.balance_batch_weights = args.balance_batch_weights
        config.normalize_outcome_weights = args.normalize_outcome_weights

        # New orchestration settings.
        config.inference_games = args.inference_games
        config.num_workers = args.workers
        config.gpu_id = args.gpu_id
        config.checkpoint_every = args.checkpoint_every
        config.store_cycle_data = args.store_cycle_data
        config.cycle_data_dir = args.cycle_data_dir
        config.worker_log_dir = args.worker_log_dir
        config.resume = args.resume
        config.seed = args.seed

    elif args.command in ("play", "bot-vs-bot", "bot-vs-bot-worker"):
        config.num_particles = args.particles
        config.num_batches = args.batches
        if hasattr(args, "gpu_id"):
            config.gpu_id = args.gpu_id

    elif args.command == "self-play-worker":
        config.num_particles = args.particles
        config.num_batches = args.batches
        config.num_channels = args.channels
        config.num_res_blocks = args.res_blocks
        config.head_channels = args.head_channels
        config.gpu_id = args.gpu_id
        config.seed = args.seed

    return config


# ── Train Command ────────────────────────────────────────────────────────────

def cmd_train(args):
    """Run synchronous or shell-parallelized training."""
    if args.inference_games < 0:
        raise ValueError("--inference-games must be nonnegative")
    if args.multi_worker and args.inference_games:
        raise ValueError("Shared inference requires a single model process. Remove --multi-worker.")
    if args.multi_worker and args.single_node:
        raise ValueError("Use either --multi-worker or --single-node, not both.")

    config = build_config(args)

    if config.store_cycle_data and args.no_store_cycle_data:
        raise ValueError("Use either --store-cycle-data or --no-store-cycle-data, not both.")

    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    # Explicit --single-node is just a readable alias for the original behavior.
    use_multi = args.multi_worker

    if use_multi:
        loop = ParallelTrainingLoop(config)
    else:
        loop = SynchronousTrainingLoop(config)
        # Apply configurable checkpoint frequency to the existing loop.
        loop.config.checkpoint_every = config.checkpoint_every
        loop.config.resume = config.resume

    loop.run()


def cmd_self_play_worker(args):
    """Internal command: execute exactly one self-play game and save its dataset."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = build_config(args)
    device = config.resolve_device()

    if device == "cpu":
        raise RuntimeError("self-play-worker requires CUDA in multi-worker mode")

    model = load_model(args.model, config, device)

    print(
        f"[worker {args.worker_id} | cycle {args.cycle}] "
        f"host={platform.node()} device={device}"
    )

    samples = self_play_trajectory(model, config)

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(samples, output_path)

    print(
        f"[worker {args.worker_id} | cycle {args.cycle}] "
        f"saved {len(samples)} samples -> {output_path}"
    )


# ── Play Command ─────────────────────────────────────────────────────────────

def cmd_play(args):
    """Interactive play against the trained model."""
    config = build_config(args)
    device = config.resolve_device()
    show_thinking = args.show_thinking

    model = load_model(args.model, config, device)

    game = HexGame(config.board_size)
    state = game.initial_state()
    n = config.board_size

    print(f"\n{'='*60}")
    print(f"  Hex {n}×{n} — You are X (connects top-bottom)")
    print(f"  AI is O (connects left-right)")
    print(f"  Enter moves as 'row col' (0-indexed)")
    print(f"  Type 'quit' to exit")
    if show_thinking:
        print(f"  🔍 Thinking mode ON — AI analysis shown each move")
    print(f"{'='*60}\n")

    while not state.is_terminal():
        print(state)
        print()

        if state.current_player == 0:
            # Human turn
            while True:
                try:
                    inp = input("Your move (row col): ").strip()
                    if inp.lower() == 'quit':
                        print("Goodbye!")
                        return

                    parts = inp.split()
                    if len(parts) != 2:
                        print("  Enter two numbers: row col")
                        continue

                    r, c = int(parts[0]), int(parts[1])
                    if not (0 <= r < n and 0 <= c < n):
                        print(f"  Out of range. Use 0-{n-1}")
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
            # AI turn
            print("AI is thinking...")
            root, policy = run_ai_search(state, model, config, device)

            if show_thinking:
                print_thinking(root, policy, n)

            # Pick the action with highest policy weight
            action = int(np.argmax(policy))
            r, c = divmod(action, n)
            print(f"AI plays: {r} {c}")

        state = state.apply(action)

    print(state)
    print()

    # Determine winner
    last_player = 1 - state.current_player
    if last_player == 0:
        print("🎉 You win!")
    else:
        print("🤖 AI wins!")


# ── Bot-vs-Bot Command ──────────────────────────────────────────────────────

def _play_single_game(
    state: HexState, model_for_player: dict, labels: dict,
    config: Config, device: str, verbose: bool, show_thinking: bool,
    game_label: str = "",
):
    """
    Play a single game from a given state to completion.

    Args:
        state: The starting HexState (can be mid-game).
        model_for_player: {0: model_obj, 1: model_obj} mapping player index to model.
        labels: {0: str, 1: str} mapping player index to display label.
        config: Search hyperparameters.
        device: Torch device.
        verbose: Show moves.
        show_thinking: Show detailed analysis.
        game_label: Header label for verbose output.

    Returns:
        (winner_player_index, num_moves_played)
    """
    n = config.board_size
    move_count = 0

    if verbose and game_label:
        print(f"{'─'*55}")
        print(f"  {game_label}")
        print(f"{'─'*55}")

    while not state.is_terminal():
        current_model = model_for_player[state.current_player]
        root, policy = run_ai_search(state, current_model, config, device)

        if show_thinking:
            player_sym = 'X' if state.current_player == 0 else 'O'
            model_label = labels[state.current_player]
            print(f"\n  [{player_sym} ({model_label}) — move {move_count + 1}]")
            print(state)
            print_thinking(root, policy, n)

        # Greedy action selection
        action = int(np.argmax(policy))
        r, c = divmod(action, n)
        move_count += 1

        if verbose and not show_thinking:
            player_sym = 'X' if state.current_player == 0 else 'O'
            model_label = labels[state.current_player]
            print(f"  Move {move_count}: {player_sym} ({model_label}) plays ({r},{c})")

        state = state.apply(action)

    winner = 1 - state.current_player

    if verbose:
        print()
        print(state)
        winner_sym = 'X' if winner == 0 else 'O'
        print(f"  → {winner_sym} ({labels[winner]}) wins in {move_count} moves\n")

    return winner, move_count


def cmd_bot_vs_bot(args):
    """
    Pit two models against each other using opening-based evaluation.

    For an N×N board, there are N² possible first moves. For each opening
    (state after one move), two games are played with the models swapped.
    This eliminates first-player advantage and ensures a fair comparison.

    Total games = 2 × N².
    """
    config = build_config(args)

    if args.parallel:
        from evaluation.parallel_bvb import ParallelBotVsBot
        ParallelBotVsBot(args, config).run()
        return

    device = config.resolve_device()
    verbose = args.verbose or args.show_thinking
    show_thinking = args.show_thinking

    n = config.board_size
    m1_path = args.model1
    m2_path = args.model2

    model1 = load_model(m1_path, config, device)
    model2 = load_model(m2_path, config, device)

    m1_label = os.path.basename(m1_path)
    m2_label = os.path.basename(m2_path)

    num_openings = n * n
    total_games = 2 * num_openings

    print(f"\n{'='*60}")
    print(f"  Model 1: {m1_label}")
    print(f"  Model 2: {m2_label}")
    print(f"  Board:   {n}×{n} Hex")
    print(f"  Method:  Opening-based (N²={num_openings} openings × 2 sides)")
    print(f"  Total:   {total_games} games")
    print(f"  Search:  V={config.num_particles}, B={config.num_batches}")
    print(f"  Select:  greedy (argmax)")
    print(f"{'='*60}")

    game = HexGame(n)
    m1_wins = 0
    m2_wins = 0
    all_lengths = []
    game_num = 0

    for opening_action in range(num_openings):
        r_open, c_open = divmod(opening_action, n)

        # Create the opening position: Player 0 (X) has placed one stone
        opening_state = game.initial_state().apply(opening_action)
        # Now it's Player 1's turn to move

        if verbose:
            print(f"\n  ══ Opening ({r_open},{c_open}) ══════════════════════════════════════")

        # ── Game A: Model1=X(placed opener), Model2=O(to move) ────────
        game_num += 1
        winner_a, length_a = _play_single_game(
            state=opening_state,
            model_for_player={0: model1, 1: model2},
            labels={0: m1_label, 1: m2_label},
            config=config, device=device,
            verbose=verbose, show_thinking=show_thinking,
            game_label=f"Game {game_num}/{total_games}: {m1_label}(X) vs {m2_label}(O)  |  opening=({r_open},{c_open})",
        )
        all_lengths.append(length_a)
        if winner_a == 0:
            m1_wins += 1
        else:
            m2_wins += 1

        if verbose:
            w_label = m1_label if winner_a == 0 else m2_label
            print(f"  Game {game_num:>3d}/{total_games}  open=({r_open},{c_open})  "
                  f"{m1_label}(X) vs {m2_label}(O)  → {w_label} wins  ({length_a} moves)")

        # ── Game B: Model2=X(placed opener), Model1=O(to move) ────────
        game_num += 1
        winner_b, length_b = _play_single_game(
            state=opening_state,
            model_for_player={0: model2, 1: model1},
            labels={0: m2_label, 1: m1_label},
            config=config, device=device,
            verbose=verbose, show_thinking=show_thinking,
            game_label=f"Game {game_num}/{total_games}: {m2_label}(X) vs {m1_label}(O)  |  opening=({r_open},{c_open})",
        )
        all_lengths.append(length_b)
        if winner_b == 0:
            m2_wins += 1
        else:
            m1_wins += 1

        if verbose:
            w_label = m2_label if winner_b == 0 else m1_label
            print(f"  Game {game_num:>3d}/{total_games}  open=({r_open},{c_open})  "
                  f"{m2_label}(X) vs {m1_label}(O)  → {w_label} wins  ({length_b} moves)")

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  RESULTS: {total_games} games on {n}×{n} Hex")
    print(f"  ({num_openings} openings × 2 sides)")
    print(f"{'='*60}")
    print(f"  {m1_label:>30s}:  {m1_wins:>3d} wins  ({m1_wins/total_games:>6.1%})")
    print(f"  {m2_label:>30s}:  {m2_wins:>3d} wins  ({m2_wins/total_games:>6.1%})")
    print(f"  Avg game length: {np.mean(all_lengths):.1f} moves")
    print(f"{'='*60}\n")


def cmd_bot_vs_bot_worker(args):
    """Internal worker: play exactly one opening-based BvB game."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    config = build_config(args)
    device = config.resolve_device()
    if device == "cpu":
        raise RuntimeError("bot-vs-bot-worker requires CUDA")

    model1 = load_model(args.model1, config, device)
    model2 = load_model(args.model2, config, device)

    m1_label = os.path.basename(args.model1)
    m2_label = os.path.basename(args.model2)
    game = HexGame(config.board_size)
    opening_state = game.initial_state().apply(args.opening_action)

    model_for_player = {
        0: model1 if args.model_x == 1 else model2,
        1: model1 if args.model_o == 1 else model2,
    }
    labels = {
        0: m1_label if args.model_x == 1 else m2_label,
        1: m1_label if args.model_o == 1 else m2_label,
    }

    start = time.time()
    winner, moves = _play_single_game(
        state=opening_state,
        model_for_player=model_for_player,
        labels=labels,
        config=config,
        device=device,
        verbose=False,
        show_thinking=False,
    )
    elapsed = time.time() - start
    winner_model = args.model_x if winner == 0 else args.model_o
    winner_label = m1_label if winner_model == 1 else m2_label

    result = {
        "game_num": args.game_num,
        "opening_action": args.opening_action,
        "opening_row": args.opening_action // config.board_size,
        "opening_col": args.opening_action % config.board_size,
        "model_x": args.model_x,
        "model_o": args.model_o,
        "winner_model": winner_model,
        "winner_label": winner_label,
        "moves": moves,
        "elapsed_sec": elapsed,
    }

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(f"Game {args.game_num}: {winner_label} wins in {moves} moves ({elapsed:.2f}s)")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.command is None:
        print("Usage: python main.py {train,play,bot-vs-bot} [options]")
        print("Run 'python main.py <command> --help' for details")
        sys.exit(1)

    if args.command == "train":
        cmd_train(args)
    elif args.command == "self-play-worker":
        cmd_self_play_worker(args)
    elif args.command == "bot-vs-bot-worker":
        cmd_bot_vs_bot_worker(args)
    elif args.command == "play":
        cmd_play(args)
    elif args.command == "bot-vs-bot":
        cmd_bot_vs_bot(args)


if __name__ == "__main__":
    main()
