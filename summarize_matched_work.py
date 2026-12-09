"""Verify and summarize matched-work logs across independent training seeds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev


ARMS = ("full_tree", "played_only", "alphazero")
MATCHES = [(arm, "fixed_alphazero") for arm in ARMS]
MATCHES += [("full_tree", arm) for arm in ARMS[1:]]


def read_seed(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    options = records[0]["options"]
    budgets = options["budgets"]
    expected_updates = 0
    training = {(r["target"], r["arm"]): r for r in records if r["event"] == "training"}
    arenas = {(r["target"], r["first"], r["second"]): r for r in records if r["event"] == "arena"}
    for budget, steps in zip(budgets, options["steps"]):
        expected_updates += steps
        for arm in ARMS:
            row = training[budget, arm]
            if (
                row["updates"] != expected_updates
                or row["processed_examples"] != expected_updates * options["batch_size"]
                or row["network_positions"] < budget
            ):
                raise ValueError(f"{path}: training budget mismatch at {budget} for {arm}")
        for first, second in MATCHES:
            arena = arenas[budget, first, second]
            if arena["games"] != 32 or not 0 <= arena["first_wins"] <= 32:
                raise ValueError(f"{path}: incomplete arena at {budget} for {first}, {second}")
    return records[0]["seed"], budgets, training, arenas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--require-seeds", type=int, default=1)
    args = parser.parse_args()
    parsed = [read_seed(path) for path in args.logs]
    seeds = [seed for seed, _, _, _ in parsed]
    if len(set(seeds)) != len(seeds) or len(seeds) != args.require_seeds:
        raise ValueError("Unexpected training seed count or duplicate seed")

    print("### Win rates under common PUCT")
    print()
    print("| Forward-pass target | Match | First arm wins by seed (of 32) | Mean | Seed SD |")
    print("|---:|---|---|---:|---:|")
    for budget in parsed[0][1]:
        for first, second in MATCHES:
            wins = [arenas[budget, first, second]["first_wins"] for _, _, _, arenas in parsed]
            rates = [win / 32 for win in wins]
            spread = f"{stdev(rates):.1%}" if len(rates) > 1 else "—"
            print(f"| {budget:,} | {first} vs {second} | {', '.join(map(str, wins))} | {mean(rates):.1%} | {spread} |")
    print()
    print("Seed order: " + ", ".join(map(str, seeds)))
    print()
    print("### Training work")
    print()
    print("| Forward-pass target | Arm | Forward passes (min–max) | Optimizer steps | Positions trained | Mean CPU seconds |")
    print("|---:|---|---:|---:|---:|---:|")
    grouped = defaultdict(list)
    for _, _, training, _ in parsed:
        for key, row in training.items():
            grouped[key].append(row)
    for (budget, arm), rows in grouped.items():
        positions = [row["network_positions"] for row in rows]
        cpu = mean(row["search_cpu_seconds"] + row["train_cpu_seconds"] for row in rows)
        print(
            f"| {budget:,} | {arm} | {min(positions):,}–{max(positions):,} | "
            f'{rows[0]["updates"]:,} | {rows[0]["processed_examples"]:,} | {cpu:.1f} |'
        )


if __name__ == "__main__":
    main()
