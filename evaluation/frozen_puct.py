"""Evaluate frozen-data training variants with paired OpenSpiel PUCT games."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hex.game import HexState
from network.model import ProbZeroNet


def arena(baseline_model, candidate_model, simulations):
    import pyspiel
    from open_spiel.python.algorithms import mcts

    game = pyspiel.load_game("hex", {"board_size": 4, "swap": False})

    class Evaluator(mcts.Evaluator):
        def __init__(self, model):
            self.model = model.eval()
            self.cache = {}

        @torch.no_grad()
        def infer(self, state):
            moves = tuple(state.history())
            if moves not in self.cache:
                native = HexState(4)
                for action in moves:
                    native = native.apply(action)
                legal = state.legal_actions()
                if sorted(legal) != native.get_legal_actions():
                    raise RuntimeError("Hex action mapping differs from OpenSpiel")
                policy, value, _ = self.model(torch.from_numpy(native.encode()).unsqueeze(0))
                probabilities = policy[0, legal].softmax(0).tolist()
                player_value = value.tanh().item()
                player_zero = player_value if state.current_player() == 0 else -player_value
                self.cache[moves] = (np.array([player_zero, -player_zero]),
                                     list(zip(legal, probabilities)))
            return self.cache[moves]

        def evaluate(self, state):
            return self.infer(state)[0]

        def prior(self, state):
            return self.infer(state)[1].copy()

    evaluators = [Evaluator(baseline_model), Evaluator(candidate_model)]
    for opening in game.new_initial_state().legal_actions():
        for candidate_side in (0, 1):
            bots = [mcts.MCTSBot(game, 1.41, simulations, ev, solve=False,
                                 random_state=np.random.RandomState(1729 + opening),
                                 child_selection_fn=mcts.SearchNode.puct_value)
                    for ev in evaluators]
            state = game.new_initial_state()
            state.apply_action(opening)
            while not state.is_terminal():
                bot = bots[int(state.current_player() == candidate_side)]
                state.apply_action(bot.mcts_search(state).best_child().action)
            yield dict(opening=opening, candidate_side=candidate_side, candidate_win=int(state.returns()[candidate_side] == 1))


MATCHUPS = (
    ("full", "played_matched_steps"),
    ("visits_ge_3", "full"),
    ("visits_ge_3", "played_matched_steps"),
)


def load_model(directory, arm):
    model = ProbZeroNet(4, num_channels=64, num_res_blocks=4, head_channels=16)
    model.load_state_dict(torch.load(directory / f"{arm}.pt", map_location="cpu", weights_only=True))
    return model.eval()


def run(args):
    torch.set_num_threads(1)
    records = []
    for cycle in ([10] if args.smoke else [0, 10, 50, 100]):
        directory = args.input / "results" / f"cycle_{cycle}"
        metrics = json.loads((directory / "results.json").read_text(encoding="utf-8"))
        if metrics["seed"] != args.seed + cycle or metrics["games"] != 20:
            raise ValueError(f"Unexpected frozen dataset at checkpoint {cycle}")
        arms = metrics["arms"]
        if arms["full"]["optimizer_steps"] != arms["played_matched_steps"]["optimizer_steps"]:
            raise ValueError("The played-position control and full-tree model must match optimizer steps")
        models = {arm: load_model(directory, arm) for arm in ("full", "played_matched_steps", "visits_ge_3")}
        for simulations in ([8] if args.smoke else [80, 40, 160]):
            for candidate, baseline in MATCHUPS:
                games = list(arena(models[baseline], models[candidate], simulations))
                if {(g["opening"], g["candidate_side"]) for g in games} != {
                    (opening, side) for opening in range(16) for side in (0, 1)
                } or len(games) != 32:
                    raise RuntimeError("Arena did not complete all openings in both colors")
                row = {
                    "seed": args.seed, "checkpoint": cycle, "simulations": simulations,
                    "candidate": candidate, "baseline": baseline,
                    "candidate_wins": sum(g["candidate_win"] for g in games),
                    "game_count": len(games),
                    "candidate_steps": arms[candidate]["optimizer_steps"],
                    "baseline_steps": arms[baseline]["optimizer_steps"],
                    "candidate_samples": arms[candidate]["samples"],
                    "baseline_samples": arms[baseline]["samples"],
                    "games": games,
                }
                records.append(row)
                args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
                print(json.dumps({key: val for key, val in row.items() if key != "games"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
