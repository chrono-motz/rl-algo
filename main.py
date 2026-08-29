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
from evaluation.bot_vs_bot import cmd_bot_vs_bot
from evaluation.play import cmd_play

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
    train_parser.add_argument("--workers", type=int, default=1,
                              help="Number of parallel self-play workers (default: 1)")
    train_parser.add_argument("--num-channels", type=int, default=64,
                              help="Number of channels in the network (default: 64)")
    train_parser.add_argument("--num-res-blocks", type=int, default=4,
                              help="Number of residual blocks in the network (default: 4)")
    train_parser.add_argument("--head-channels", type=int, default=32,
                              help="Number of channels in the policy/value heads (default: 32)")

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
    play_parser.add_argument("--human-player",choices=["X", "O"],default="X",
                             help="Human player's side: X or O (default: X)")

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
    bvb_parser.add_argument("--workers", type=int, default=1,
                            help="Number of parallel self-play workers (default: 1)")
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
        config.num_workers = args.workers
        config.head_channels = args.head_channels
        config.num_channels = args.num_channels
        config.num_res_blocks = args.num_res_blocks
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
