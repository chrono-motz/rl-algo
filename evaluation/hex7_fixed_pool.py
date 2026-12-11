"""Evaluate saved native-study models against a fixed pool on 7x7 Hex."""
import argparse
from pathlib import Path

import torch

from evaluation import native_study as study


def evaluator(checkpoint, arm):
    model = study.model_for_hex()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return study.ArenaEvaluator(model, player_zero_value=arm == "alpha")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    study.BOARD = 7
    starts = study.starting_positions(study.hex_game())
    pool = [(arm, cycle) for arm in ("full", "alpha") for cycle in (5, 10)]
    with args.output.open("w", encoding="utf-8") as out:
        for row in study.read_cycles(args.candidate):
            if not row["checkpoint"]:
                continue
            cycle = row["cycle"]
            player = evaluator(args.candidate / f"cycle_{cycle:03d}.pt", row["arm"])
            for arm, ref_cycle in pool:
                ref = evaluator(args.pool / arm / f"cycle_{ref_cycle:03d}.pt", arm)
                games = study.play_arena((player, ref), 80, starts)
                study.write_event(out, {
                    "seed": row["seed"], "arm": row["arm"], "cycle": cycle,
                    "positions": row["positions"], "updates": row["updates"],
                    "reference_arm": arm, "reference_cycle": ref_cycle,
                    "simulations": 80, "wins": sum(g["full_win"] for g in games),
                    "games": games,
                })


if __name__ == "__main__":
    main()
