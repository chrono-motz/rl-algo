"""
ProbZero for Hex — Entry Point.

Usage:
    python main.py train      --board-size 5
    python main.py train      --board-size 7 --cycles 100 --particles 128
    python main.py play       --board-size 5 --model checkpoints/model_cycle_50.pt
    python main.py play       --board-size 5 --model checkpoint.pt --show-thinking
    python main.py bot-vs-bot --board-size 5 --model checkpoint.pt --num-games 20
"""

import argparse
import math
import sys
import os
import numpy as np
import torch

from config import Config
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
        (root, policy, action): SearchNode root, full policy array, chosen action index.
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
    train_parser.add_argument("--device", type=str, default="auto",
                              help="Device: auto/cuda/cpu (default: auto)")
    train_parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                              help="Checkpoint directory (default: checkpoints)")
    train_parser.add_argument("--no-buffer", action="store_true", default=False,
                              help="Disable replay buffer; train only on each cycle's fresh data")
    train_parser.add_argument("--buffer-size", type=int, default=100_000,
                              help="Replay buffer capacity (default: 100000)")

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
                                       help="Run bot-vs-bot games to evaluate model strength")
    bvb_parser.add_argument("--board-size", "-n", type=int, default=5,
                            help="Board size N (default: 5)")
    bvb_parser.add_argument("--model", "-m", type=str, required=True,
                            help="Path to model checkpoint")
    bvb_parser.add_argument("--particles", type=int, default=128,
                            help="Particles for search (default: 128)")
    bvb_parser.add_argument("--batches", type=int, default=16,
                            help="Simulation batches per move (default: 16)")
    bvb_parser.add_argument("--device", type=str, default="auto",
                            help="Device: auto/cuda/cpu (default: auto)")
    bvb_parser.add_argument("--num-games", "-g", type=int, default=10,
                            help="Number of games to play (default: 10)")
    bvb_parser.add_argument("--verbose", "-v", action="store_true", default=False,
                            help="Show board state after each move")
    bvb_parser.add_argument("--show-thinking", "-t", action="store_true", default=False,
                            help="Show detailed analysis for each move (implies --verbose)")

    return parser.parse_args()


def build_config(args) -> Config:
    """Build a Config from parsed arguments."""
    config = Config()
    config.board_size = args.board_size
    config.device = args.device

    if args.command == "train":
        config.num_cycles = args.cycles
        config.games_per_cycle = args.games
        config.num_particles = args.particles
        config.num_batches = args.batches
        config.learning_rate = args.lr
        config.num_channels = args.channels
        config.num_res_blocks = args.res_blocks
        config.checkpoint_dir = args.checkpoint_dir
        config.use_replay_buffer = not args.no_buffer
        config.replay_buffer_size = args.buffer_size
    elif args.command in ("play", "bot-vs-bot"):
        config.num_particles = args.particles
        config.num_batches = args.batches

    return config


# ── Train Command ────────────────────────────────────────────────────────────

def cmd_train(args):
    """Run the synchronous training loop."""
    config = build_config(args)

    loop = SynchronousTrainingLoop(config)
    loop.run()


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

def cmd_bot_vs_bot(args):
    """Run multiple bot-vs-bot games to evaluate model strength."""
    config = build_config(args)
    device = config.resolve_device()
    num_games = args.num_games
    verbose = args.verbose or args.show_thinking
    show_thinking = args.show_thinking

    model = load_model(args.model, config, device)

    n = config.board_size
    game = HexGame(n)

    print(f"\n{'='*60}")
    print(f"  Bot-vs-Bot: {num_games} games on {n}×{n} Hex")
    print(f"  X (Player 0) connects top-bottom")
    print(f"  O (Player 1) connects left-right")
    print(f"  Particles={config.num_particles}, Batches={config.num_batches}")
    print(f"{'='*60}\n")

    results = {0: 0, 1: 0}          # wins by player index
    game_lengths = []

    for g in range(1, num_games + 1):
        state = game.initial_state()
        move_count = 0

        if verbose:
            print(f"{'─'*40}")
            print(f"  Game {g}/{num_games}")
            print(f"{'─'*40}")

        while not state.is_terminal():
            root, policy = run_ai_search(state, model, config, device)

            if show_thinking:
                player_name = 'X' if state.current_player == 0 else 'O'
                print(f"\n  [{player_name}'s turn — move {move_count + 1}]")
                print(state)
                print_thinking(root, policy, n)

            # Sample action proportionally (stochastic, since that's the point —
            # randomness from particle routing makes each game different)
            legal = state.get_legal_actions()
            legal_policy = np.zeros_like(policy)
            for a in legal:
                legal_policy[a] = policy[a]
            total = legal_policy.sum()
            if total > 0:
                legal_policy /= total
            else:
                for a in legal:
                    legal_policy[a] = 1.0 / len(legal)

            action = np.random.choice(len(legal_policy), p=legal_policy)
            r, c = divmod(action, n)
            move_count += 1

            if verbose and not show_thinking:
                player_name = 'X' if state.current_player == 0 else 'O'
                print(f"  Move {move_count}: {player_name} plays ({r},{c})")

            state = state.apply(action)

        # Determine winner
        winner = 1 - state.current_player  # Last player to move
        results[winner] += 1
        game_lengths.append(move_count)
        winner_name = 'X' if winner == 0 else 'O'

        if verbose:
            print()
            print(state)
            print(f"  → {winner_name} wins in {move_count} moves\n")
        else:
            print(f"  Game {g:>3d}/{num_games}: {winner_name} wins in {move_count} moves")

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  RESULTS: {num_games} games on {n}×{n} Hex")
    print(f"{'='*60}")
    print(f"  X (top-bottom) wins: {results[0]:>4d}  ({results[0]/num_games:>6.1%})")
    print(f"  O (left-right) wins: {results[1]:>4d}  ({results[1]/num_games:>6.1%})")
    print(f"  Avg game length:     {np.mean(game_lengths):>6.1f} moves")
    print(f"  Min / Max length:    {min(game_lengths)} / {max(game_lengths)} moves")
    print(f"{'='*60}\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.command is None:
        print("Usage: python main.py {train,play,bot-vs-bot} [options]")
        print("Run 'python main.py <command> --help' for details")
        sys.exit(1)

    if args.command == "train":
        cmd_train(args)
    elif args.command == "play":
        cmd_play(args)
    elif args.command == "bot-vs-bot":
        cmd_bot_vs_bot(args)


if __name__ == "__main__":
    main()
