"""Track the archived 5x5 models against one fixed checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import hex5_longitudinal as previous
from evaluation.hex5_saved_arena import evaluator


def policy_arena(evaluators, starts):
    results = []
    game = previous.hex_game()
    for kind, history in starts:
        for candidate_side in (0, 1):
            state = game.new_initial_state()
            for move in history:
                state.apply_action(move)
            while not state.is_terminal():
                bot = evaluators[int(state.current_player() != candidate_side)]
                state.apply_action(max(bot.prior(state), key=lambda pair: pair[1])[0])
            results.append({"kind": kind, "opening": history, "full_side": candidate_side,
                            "full_win": int(state.returns()[candidate_side] == 1)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    starts = previous.starting_positions(previous.hex_game())
    reference = ("alpha", 12345, 50)
    for arm in ("full", "alpha"):
        for cycle in (5, 10, 25, 50, 75, 100):
            players = (evaluator(args.checkpoints, arm, args.seed, cycle),
                       evaluator(args.checkpoints, *reference))
            for simulations in (0, 80):
                games = previous.play_arena(players, simulations, starts) if simulations else policy_arena(players, starts)
                print(json.dumps({"arm": arm, "seed": args.seed, "cycle": cycle,
                                  "reference": reference, "simulations": simulations,
                                  "wins": sum(row["full_win"] for row in games), "games": games}), flush=True)


if __name__ == "__main__":
    main()
