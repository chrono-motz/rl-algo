"""Re-use the archived 5x5 models for final and early-checkpoint controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import hex5_longitudinal as previous


def starting_positions():
    rng = np.random.default_rng(570205)
    game = previous.hex_game()
    starts = [("opening", (move,)) for move in range(25)]
    seen = set()
    for ply in (5, 9, 13, 17):
        count = 0
        while count < 16:
            state = game.new_initial_state()
            for _ in range(ply):
                if state.is_terminal():
                    break
                state.apply_action(int(rng.choice(state.legal_actions())))
            if state.is_terminal() or str(state) in seen:
                continue
            seen.add(str(state))
            starts.append((f"ply-{ply}", tuple(state.history())))
            count += 1
    return starts


def evaluator(checkpoints, arm, seed, cycle):
    model = previous.model_for_hex()
    path = checkpoints / f"hex5-{arm}-{seed}" / f"cycle_{cycle:03d}.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return previous.ArenaEvaluator(model, player_zero_value=arm == "alpha")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    starts = starting_positions()
    cross_seed = previous.SEEDS[(previous.SEEDS.index(args.seed) + 1) % len(previous.SEEDS)]
    pairings = [
        ("alpha", args.seed, 100, 100),
        ("alpha", cross_seed, 100, 100),
        ("matched", args.seed, 100, 100),
        ("alpha", args.seed, 10, 100),
        ("alpha", args.seed, 100, 10),
        ("full", args.seed, 100, 10),
    ]
    for arm, opponent_seed, full_cycle, other_cycle in pairings:
        if arm == "matched":
            full_rows = previous.read_cycles(args.checkpoints / f"hex5-full-{args.seed}")
            other_rows = previous.read_cycles(args.checkpoints / f"hex5-matched-{opponent_seed}")
            assert full_rows[-1]["updates"] == other_rows[-1]["updates"]
        evaluators = (
            evaluator(args.checkpoints, "full", args.seed, full_cycle),
            evaluator(args.checkpoints, arm, opponent_seed, other_cycle),
        )
        rows = previous.play_arena(evaluators, 80, starts)
        print(json.dumps({
            "seed": args.seed, "opponent": arm, "opponent_seed": opponent_seed,
            "full_cycle": full_cycle, "opponent_cycle": other_cycle,
            "simulations": 80, "games": rows,
        }), flush=True)


if __name__ == "__main__":
    main()
