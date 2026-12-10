"""Train and evaluate the independent 5×5 Hex learning curves."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyspiel
import torch
from open_spiel.python.algorithms import mcts

from config import Config
from hex.game import HexState
from network.model import ProbZeroNet
from training.self_play import self_play_trajectory
from training.trainer import ReplayBuffer, train_network


BOARD = 5
ARMS = ("full", "trajectory", "matched", "alpha")
SEEDS = (12345, 23456, 34567, 45678, 56789)


def model_for_hex():
    return ProbZeroNet(BOARD, num_channels=64, num_res_blocks=4, head_channels=16)


def training_config():
    return Config(board_size=BOARD, num_channels=64, num_res_blocks=4, head_channels=16,
                  num_particles=16, num_batches=10, batch_size=256, device="cpu",
                  use_replay_buffer=False, outcome_value_bootstrap=True,
                  normalize_outcome_weights=True, explored_policy_targets=True,
                  balance_batch_weights=True)


def hex_game():
    return pyspiel.load_game("hex", {"board_size": BOARD, "swap": False, "plain_obs_tensor": True})


def write_event(log, record):
    line = json.dumps(record, allow_nan=False)
    log.write(line + "\n")
    log.flush()
    print(line, flush=True)


def checkpoint(directory, cycle, model):
    torch.save(model.state_dict(), directory / f"cycle_{cycle:03d}.pt")


def initial_digest(model):
    digest = sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()


def read_cycles(directory):
    return [json.loads(line) for line in (directory / "cycles.jsonl").read_text().splitlines()]


def repeat_to_size(samples, count, rng):
    if count < len(samples):
        raise ValueError("Matched-step control would discard original trajectory samples")
    repeated = list(samples)
    while len(repeated) < count:
        needed = min(count - len(repeated), len(samples))
        repeated.extend(samples[i] for i in rng.permutation(len(samples))[:needed])
    return repeated


def train_probzero(args, model, log):
    config = training_config()
    full = read_cycles(args.reference) if args.arm == "matched" else None
    initialization = initial_digest(model)
    if full is not None and (len(full) != args.cycles or any(
            r["seed"] != args.seed or r["initialization"] != initialization for r in full)):
        raise ValueError("Full-tree reference differs in seed, run length or initialization")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    repeat_rng = np.random.default_rng(args.seed + 100_000)
    positions = 0
    updates = 0

    def count_positions(_, inputs):
        nonlocal positions
        if not model.training:
            positions += inputs[0].shape[0]

    with model.register_forward_pre_hook(count_positions):
        for cycle in range(1, args.cycles + 1):
            collected, trajectory = [], []
            root_coverage = []
            def observe(nodes, played, counts, keys, samples):
                root_coverage.append(len(nodes[played[0]].explored_actions))
                played_keys = set(played)
                trajectory.extend(sample for key, sample in zip(keys, samples) if key in played_keys)

            for _ in range(args.games):
                collected.extend(self_play_trajectory(model, config, observe_game=observe))
            samples = collected if args.arm == "full" else trajectory
            unique_rows = len(samples)
            if not unique_rows:
                raise RuntimeError(f"Empty training dataset at cycle {cycle}")
            if full is not None:
                samples = repeat_to_size(samples, full[cycle - 1]["trained_rows"], repeat_rng)
            buffer = ReplayBuffer(len(samples))
            buffer.add_samples(samples)
            observed_steps = []
            with optimizer.register_step_post_hook(lambda *_: observed_steps.append(None)):
                losses = train_network(model, buffer, config, optimizer)
            if full is not None and len(observed_steps) != full[cycle - 1]["cycle_updates"]:
                raise RuntimeError("Optimizer updates did not match the full-tree arm")
            updates += len(observed_steps)
            saved = cycle % args.every == 0 or cycle == args.cycles
            if saved:
                checkpoint(args.output, cycle, model)
            write_event(log, {
                "arm": args.arm, "seed": args.seed, "cycle": cycle, "checkpoint": saved,
                "positions": positions, "initialization": initialization, "games": cycle * args.games,
                "generated_rows": len(collected), "played_rows": len(trajectory),
                "training_rows": unique_rows, "trained_rows": len(samples), "updates": updates,
                "cycle_updates": len(observed_steps), "root_actions_explored": float(np.mean(root_coverage)),
                **losses,
            })


def train_alpha(args, model, log):
    import jax.numpy as jnp
    from open_spiel.python.algorithms.alpha_zero import alpha_zero, replay_buffer, utils
    from open_spiel.python.algorithms.alpha_zero.evaluator import AlphaZeroEvaluator
    from open_spiel.python.utils.file_logger import FileLogger

    from evaluation.alpha_zero_adapter import SharedAlphaZeroModel, encode_open_spiel_hex

    initialization = initial_digest(model)
    reference = read_cycles(args.reference)
    if len(reference) != args.cycles or any(
            r["seed"] != args.seed or r["initialization"] != initialization for r in reference):
        raise ValueError("Full-tree reference differs in seed, run length or initialization")
    config = training_config()
    game = hex_game()
    rng = np.random.default_rng(7523)
    for _ in range(12):
        state, native = game.new_initial_state(), HexState(BOARD)
        while not state.is_terminal():
            if (sorted(state.legal_actions()) != native.get_legal_actions() or
                    not np.array_equal(encode_open_spiel_hex(state.observation_tensor(), BOARD), native.encode())):
                raise RuntimeError("OpenSpiel and ProbZero 5×5 observations differ")
            action = int(rng.choice(state.legal_actions()))
            state.apply_action(action)
            native = native.apply(action)
            if state.is_terminal() != native.is_terminal():
                raise RuntimeError("OpenSpiel and ProbZero disagree on terminal state")
        if state.returns()[native.current_player] != native.get_outcome():
            raise RuntimeError("OpenSpiel and ProbZero disagree on terminal outcome")

    alpha = SharedAlphaZeroModel(model, config.learning_rate, config.weight_decay)
    evaluator = AlphaZeroEvaluator(game, alpha)
    bots = tuple(mcts.MCTSBot(
        game, 1.41, 40, evaluator, solve=False, random_state=np.random.RandomState(args.seed + i),
        child_selection_fn=mcts.SearchNode.puct_value, dirichlet_noise=(0.25, 1.0),
        dont_return_chance_node=True,
    ) for i in range(2))
    replay_size = 8192
    replay = replay_buffer.Buffer(replay_size, force_cpu=True)
    states_per_update = replay_size // 4
    pending = games = updates = learner_steps = 0
    with FileLogger(str(args.output), "alpha_actor", True) as logger:
        for target in reference:
            collected = 0
            while alpha.positions < target["positions"]:
                trajectory = alpha_zero._play_game(logger, games + 1, game, bots, 1.0, 2)
                games += 1
                for state in trajectory.states:
                    replay.append(utils.TrainInput(
                        observation=jnp.asarray(state.observation, dtype=jnp.float32),
                        legals_mask=jnp.asarray(state.legals_mask, dtype=jnp.bool_),
                        policy=jnp.asarray(state.policy, dtype=jnp.float32),
                        value=jnp.asarray(trajectory.returns[0], dtype=jnp.float32),
                    ))
                collected += len(trajectory.states)
                pending += len(trajectory.states)
                if pending >= states_per_update:
                    steps = len(replay) // 128
                    for _ in range(steps):
                        batch = replay.sample(128)
                        samples = [SimpleNamespace(observation=o, legals_mask=m, policy=p, value=v)
                                   for o, m, p, v in zip(np.asarray(batch.observation),
                                                         np.asarray(batch.legals_mask),
                                                         np.asarray(batch.policy), np.asarray(batch.value))]
                        losses = alpha.update_batch(samples)
                        if not all(np.isfinite(loss) for loss in vars(losses).values()):
                            raise RuntimeError("Nonfinite AlphaZero losses")
                    updates += steps
                    learner_steps += 1
                    pending = 0
                    evaluator.clear_cache()
            cycle = target["cycle"]
            if target["checkpoint"]:
                checkpoint(args.output, cycle, model)
            write_event(log, {
                "arm": args.arm, "seed": args.seed, "cycle": cycle, "checkpoint": target["checkpoint"],
                "positions": alpha.positions, "target_positions": target["positions"],
                "initialization": initialization, "games": games, "generated_rows": collected,
                "replay_size": len(replay), "updates": updates, "learner_steps": learner_steps,
            })
    if updates == 0:
        raise RuntimeError("Run did not reach an AlphaZero learner update")


class ArenaEvaluator(mcts.Evaluator):
    def __init__(self, model, player_zero_value=False):
        self.model = model.eval()
        self.player_zero_value = player_zero_value
        self.cache = {}

    @torch.inference_mode()
    def infer(self, state):
        history = tuple(state.history())
        if history not in self.cache:
            native = HexState(BOARD)
            for action in history:
                native = native.apply(action)
            legal = state.legal_actions()
            if sorted(legal) != native.get_legal_actions():
                raise RuntimeError("OpenSpiel and ProbZero legal actions differ")
            logits, value, _ = self.model(torch.from_numpy(native.encode()).unsqueeze(0))
            value = value.tanh().item()
            if not self.player_zero_value and state.current_player() == 1:
                value = -value
            probabilities = logits[0, legal].softmax(0).tolist()
            self.cache[history] = (np.array([value, -value]), list(zip(legal, probabilities)))
        return self.cache[history]

    def evaluate(self, state):
        return self.infer(state)[0]

    def prior(self, state):
        return self.infer(state)[1].copy()


def starting_positions(game):
    starts = [("opening", (move,)) for move in range(BOARD ** 2)]
    rng = np.random.default_rng(512_195)
    seen = set()
    for ply in (6, 10):
        added = 0
        while added < 4:
            state = game.new_initial_state()
            for _ in range(ply):
                if state.is_terminal():
                    break
                state.apply_action(int(rng.choice(state.legal_actions())))
            if state.is_terminal() or str(state) in seen:
                continue
            seen.add(str(state))
            starts.append(("midgame", tuple(state.history())))
            added += 1
    return starts


def play_arena(evaluators, simulations, starts):
    game = hex_game()
    rows = []
    for opening_id, (kind, history) in enumerate(starts):
        for full_side in (0, 1):
            state = game.new_initial_state()
            for move in history:
                state.apply_action(move)
            bots = [mcts.MCTSBot(game, 1.41, simulations, evaluator, solve=False,
                                 random_state=np.random.RandomState(4177 + opening_id),
                                 child_selection_fn=mcts.SearchNode.puct_value)
                    for evaluator in evaluators]
            while not state.is_terminal():
                bot = bots[int(state.current_player() != full_side)]
                state.apply_action(bot.mcts_search(state).best_child().action)
            rows.append({"kind": kind, "opening": history, "full_side": full_side,
                         "full_win": int(state.returns()[full_side] == 1)})
    return rows


def evaluate_curves(args):
    full = read_cycles(args.reference)
    opposition = read_cycles(args.comparison)
    if full[0]["initialization"] != opposition[0]["initialization"]:
        raise ValueError("Comparison checkpoints use different initial weights")
    other_anchors = [row for row in opposition if row["checkpoint"]]
    starts = starting_positions(hex_game())
    if args.smoke:
        starts = starts[:2] + starts[-2:]
    with args.output.open("w", encoding="utf-8") as log:
        for row in full:
            if not row["checkpoint"]:
                continue
            anchor = min(other_anchors, key=lambda entry: abs(entry["positions"] - row["positions"]))
            models = [model_for_hex(), model_for_hex()]
            for model, directory, entry in zip(models, (args.reference, args.comparison), (row, anchor)):
                model.load_state_dict(torch.load(
                    directory / f'cycle_{entry["cycle"]:03d}.pt', map_location="cpu", weights_only=True))
            evaluators = (ArenaEvaluator(models[0]), ArenaEvaluator(models[1], args.arm == "alpha"))
            budgets = (8,) if args.smoke else (80, 40, 160) if row["cycle"] in (10, 50, 100) else (80,)
            for simulations in budgets:
                games = play_arena(evaluators, simulations, starts)
                write_event(log, {
                    "seed": args.seed, "opponent": args.arm, "simulations": simulations,
                    "full_cycle": row["cycle"], "opponent_cycle": anchor["cycle"],
                    "full_positions": row["positions"], "opponent_positions": anchor["positions"],
                    "full_wins": sum(r["full_win"] for r in games), "games": games,
                })


def summarize(path, output):
    groups = defaultdict(list)
    files = list(path.glob("*/arena.jsonl"))
    assert len(files) == 15, len(files)
    for file in files:
        for line in file.read_text().splitlines():
            row = json.loads(line)
            assert len(row["games"]) == 66
            groups[(row["opponent"], row["simulations"], row["full_cycle"])].append(row)
    rows = ["## Independent 5×5 Hex learning curves", "",
            "| Opponent | Simulations | Full-tree cycle | Full-tree wins | Median budget gap |",
            "|---|---:|---:|---:|---:|"]
    for (arm, simulations, cycle), matches in sorted(groups.items()):
        assert sorted(r["seed"] for r in matches) == list(SEEDS)
        wins = sum(r["full_wins"] for r in matches)
        gap = np.median([abs(r["opponent_positions"] / r["full_positions"] - 1) for r in matches])
        rows.append(f"| {arm} | {simulations} | {cycle} | {wins}/330 | {gap:.1%} |")
    rows.extend(["", "### Mean win rate integrated over overlapping self-play budgets", "",
                 "| Opponent | Per-seed area (80 simulations) | Mean |",
                 "|---|---|---:|"])
    for arm in ARMS[1:]:
        areas = []
        for seed in SEEDS:
            records = sorted((r for (name, budget, _), matches in groups.items()
                              if name == arm and budget == 80 for r in matches if r["seed"] == seed),
                             key=lambda r: r["full_positions"])
            # Compare measured checkpoint pairs at their mean budget, within 10% of one another.
            records = [r for r in records if abs(r["opponent_positions"] / r["full_positions"] - 1) <= .10]
            x = [(r["full_positions"] + r["opponent_positions"]) / 2 for r in records]
            y = [r["full_wins"] / len(r["games"]) for r in records]
            if len(x) >= 2:
                integral = sum((right-left) * (first+second) / 2
                               for left, right, first, second in zip(x, x[1:], y, y[1:]))
                areas.append((seed, integral / (x[-1] - x[0]), x[0], x[-1]))
        values = ", ".join(f"{seed} = {value:.1%} ({lo:,.0f}–{hi:,.0f})"
                           for seed, value, lo, hi in areas)
        mean = f"{np.mean([r[1] for r in areas]):.1%}" if areas else "Unavailable"
        rows.append(f"| {arm} | {values} | {mean} |")
    with output.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("train", "arena", "summary"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.operation == "summary":
        summarize(args.reference, args.output)
    elif args.operation == "arena":
        evaluate_curves(args)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        model = model_for_hex()
        checkpoint(args.output, 0, model)
        with (args.output / "cycles.jsonl").open("w", encoding="utf-8") as log:
            if args.arm == "alpha":
                train_alpha(args, model, log)
            else:
                train_probzero(args, model, log)


if __name__ == "__main__":
    main()

