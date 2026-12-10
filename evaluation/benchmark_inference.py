"""Measure end-to-end self-play with a fixed network and per-game seeds."""

import argparse
from dataclasses import replace
import json
from time import perf_counter

import torch

from config import Config
from network.model import ProbZeroNet
from training.self_play import shared_self_play


def measure(model, config, cycle):
    sizes = []
    device = config.resolve_device()
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with model.register_forward_pre_hook(lambda _, args: sizes.append(len(args[0]))):
        samples = sum(len(rows) for rows in shared_self_play(model, config, cycle))
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    return {
        "device": device, "seed": config.seed, "cycle": cycle, "games": config.games_per_cycle,
        "board_size": config.board_size, "inference_games": config.inference_games,
        "evaluated_positions": sum(sizes), "forward_calls": len(sizes),
        "mean_batch": sum(sizes) / len(sizes), "max_batch": max(sizes),
        "samples": samples, "seconds": seconds, "positions_per_second": sum(sizes) / seconds,
        "peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                 if device.startswith("cuda") else None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--board-size", type=int, default=5)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--widths", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    if min(args.widths + [args.games, args.repeats, args.board_size]) < 1:
        parser.error("Widths, board size, game count and repeats must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    config = Config(board_size=args.board_size, seed=args.seed, device=args.device,
                    num_particles=16, num_batches=10, games_per_cycle=args.games,
                    num_channels=64, num_res_blocks=4, head_channels=16,
                    outcome_value_bootstrap=True, explored_policy_targets=True)
    model = ProbZeroNet(config.board_size, config.num_channels, config.num_res_blocks,
                        config.head_channels).to(config.resolve_device()).eval()
    for width in args.widths:
        settings = replace(config, inference_games=width)
        measure(model, replace(settings, games_per_cycle=min(width, args.games)), 0)
        for cycle in range(1, args.repeats + 1):
            print(json.dumps(measure(model, settings, cycle)), flush=True)


if __name__ == "__main__":
    main()
