"""Play saved ProbZero and AlphaZero checkpoints with identical OpenSpiel search."""

import argparse
import json
from pathlib import Path

from benchmark_open_spiel import configure_cpu


def run(args, emit):
    configure_cpu()

    import numpy as np
    import pyspiel
    import torch
    from open_spiel.python.algorithms import mcts
    from open_spiel.python.algorithms.alpha_zero import evaluator

    from benchmark_az_model import encode_open_spiel_hex
    from network.model import ProbZeroNet

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (args.checkpoints / "benchmark.jsonl").open(encoding="utf-8") as source_log:
        source = json.loads(source_log.readline())
    options = source["options"]
    board_size = options["board_size"]
    transpose = source["transpose"]
    game = pyspiel.load_game("hex", source["hex_options"])
    if source["hex_options"]["swap"] or not source["hex_options"]["plain_obs_tensor"]:
        raise ValueError("Checkpoint evaluation requires plain no-swap Hex")

    class Predictor:
        def __init__(self, name, milestone):
            self.model = ProbZeroNet(
                board_size, options["width"], options["depth"], options["head_channels"]
            )
            path = args.checkpoints / f"{name}_{milestone}.pt"
            self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.model.eval()
            self.side_to_move_value = name == "probzero"

        @torch.inference_mode()
        def inference(self, observation, legals_mask):
            encoding = encode_open_spiel_hex(observation, board_size, transpose=transpose)
            logits, value, _ = self.model(torch.from_numpy(encoding).unsqueeze(0))
            if transpose:
                logits = logits.reshape(board_size, board_size).T
            logits = logits.flatten()
            mask = torch.as_tensor(legals_mask, dtype=torch.bool).reshape_as(logits)
            value = value.tanh().reshape(())
            # OpenSpiel's evaluator consumes values in player 0's perspective.
            if self.side_to_move_value and int(encoding.sum()) % 2:
                value = -value
            return value.numpy(), logits.masked_fill(~mask, -torch.inf).softmax(0).numpy()

    class CountedMCTS(mcts.MCTSBot):
        def __init__(self, simulations, evaluator, seed):
            super().__init__(
                game, 1.41, simulations, evaluator, solve=False,
                random_state=np.random.RandomState(seed),
                child_selection_fn=mcts.SearchNode.puct_value,
                dirichlet_noise=None, dont_return_chance_node=True,
            )
            self.fresh_nodes = 0
            self.moves = 0

        def _apply_tree_policy(self, root, state):
            path, leaf = super()._apply_tree_policy(root, state)
            self.fresh_nodes += int(path[-1].explore_count == 0)
            return path, leaf

        def choose(self, state):
            self.moves += 1
            return self.mcts_search(state).best_child().action

    emit({
        "event": "configuration", "source": source, "milestones": args.milestones,
        "simulations": args.simulations, "search_seed": args.seed,
        "puct": 1.41, "move_selection": "OpenSpiel best_child", "dirichlet_noise": False,
        "solve": False, "threads": 1,
        "probzero_value": "tanh(search value), converted from side to move to player 0",
        "alphazero_value": "tanh(value) in player 0 perspective",
    })

    for milestone in args.milestones:
        predictors = [Predictor(name, milestone) for name in ("probzero", "alphazero")]
        for simulations in args.simulations:
            wins = [0, 0]
            moves = [0, 0]
            fresh_nodes = [0, 0]
            for opening in game.new_initial_state().legal_actions():
                for prob_player in (0, 1):
                    state = game.new_initial_state()
                    state.apply_action(opening)
                    bots = [
                        CountedMCTS(simulations, evaluator.AlphaZeroEvaluator(game, predictor),
                                    (args.seed + opening) % (2**32))
                        for predictor in predictors
                    ]
                    while not state.is_terminal():
                        bot = bots[int(state.current_player() != prob_player)]
                        state.apply_action(bot.choose(state))
                    winner = int(state.returns()[prob_player] < 0)
                    wins[winner] += 1
                    for index, bot in enumerate(bots):
                        moves[index] += bot.moves
                        fresh_nodes[index] += bot.fresh_nodes
                    emit({
                        "event": "game", "milestone": milestone, "simulations": simulations,
                        "opening": opening, "probzero_player": prob_player,
                        "probzero_win": winner == 0,
                    })
            emit({
                "event": "arena", "milestone": milestone, "simulations": simulations,
                "probzero_wins": wins[0], "alphazero_wins": wins[1],
                "probzero_fresh_nodes_per_move": fresh_nodes[0] / moves[0],
                "alphazero_fresh_nodes_per_move": fresh_nodes[1] / moves[1],
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--milestones", type=int, nargs="+", default=[100000, 25000, 50000])
    parser.add_argument("--simulations", type=int, nargs="+", default=[40, 80, 160])
    parser.add_argument("--seed", type=int, default=12746)
    args = parser.parse_args()
    if min(args.simulations) < 2 or min(args.milestones) < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive milestones, at least two simulations, and a 32-bit seed")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "results.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        def emit(record):
            line = json.dumps(record, allow_nan=False)
            log.write(line + "\n")
            if record["event"] != "game":
                print(line, flush=True)

        run(args, emit)


if __name__ == "__main__":
    main()
