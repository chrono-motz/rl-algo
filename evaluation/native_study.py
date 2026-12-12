"""Train and evaluate the independent 5Ãƒâ€”5 Hex learning curves."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyspiel
import torch
from open_spiel.python.algorithms import mcts

from config import Config
from hex.game import HexState
from evaluation.openspiel_resnet import NativeLearner, OpenSpielHexResNet, hex_observation_nhwc
from open_spiel.python.algorithms.alpha_zero import model_linen
from training.self_play import self_play_trajectory
from training.trainer import ReplayBuffer, train_network


BOARD = 5
ARMS = ("full", "trajectory", "matched", "alpha", "no-bootstrap", "no-outcome")
WIDTH = 64
DEPTH = 4
SEEDS = (12345, 23456, 34567, 45678, 56789)


def model_for_hex(outcome=True):
    return OpenSpielHexResNet((BOARD, BOARD, 3), BOARD, WIDTH, DEPTH, outcome)


def upstream_model(seed, path=None):
    config = training_config()
    return model_linen.Model.build_model(
        "resnet", (BOARD, BOARD, 3), BOARD * BOARD,
        WIDTH, DEPTH, config.weight_decay, config.learning_rate, path, seed,
    )


def verify_predictor(upstream, port):
    game = hex_game()
    assert tuple(game.observation_tensor_shape()) == (3, BOARD, BOARD)
    assert port.stem[0].in_channels == 3
    assert port.value.hidden.in_features == BOARD**2
    assert [p.shape for p in port.value.parameters()] == [p.shape for p in port.outcome.parameters()]
    probe = np.arange(3 * BOARD**2).reshape(3, BOARD, BOARD)
    channels_last = hex_observation_nhwc(probe, BOARD)
    for row in range(BOARD):
        for col in range(BOARD):
            np.testing.assert_array_equal(channels_last[row, col], probe[:, row, col])
    rng = np.random.default_rng(7523)
    for _ in range(3):
        state, native = game.new_initial_state(), HexState(BOARD)
        while not state.is_terminal():
            encoded = torch.from_numpy(native.encode()[None])
            observation = hex_observation_nhwc(state.observation_tensor(), BOARD)
            np.testing.assert_array_equal(port.observation(encoded)[0].numpy(), observation)
            mask = np.asarray(state.legal_actions_mask(), dtype=bool)
            ref_value, ref_policy = upstream.inference(observation, mask)
            with torch.inference_mode():
                logits, value, _ = port(encoded)
            probabilities = logits[0].masked_fill(~torch.from_numpy(mask), -torch.inf).softmax(0)
            np.testing.assert_allclose(probabilities.numpy(), ref_policy, atol=2e-6, rtol=1e-5)
            np.testing.assert_allclose(value.tanh().item(), ref_value, atol=2e-6, rtol=1e-5)
            action = int(rng.choice(state.legal_actions()))
            state.apply_action(action)
            native = native.apply(action)
            assert state.is_terminal() == native.is_terminal()
        assert state.returns()[native.current_player] == native.get_outcome()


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
    config.num_particles = args.particles
    for key, value in PILOTS[args.pilot].items():
        setattr(config, key, value)
    if args.arm == "no-bootstrap":
        config.outcome_value_bootstrap = False
    full = read_cycles(args.reference) if args.arm == "matched" else None
    initialization = initial_digest(model)
    if full is not None and (len(full) != args.cycles or any(
            r["seed"] != args.seed or r["initialization"] != initialization for r in full)):
        raise ValueError("Full-tree reference differs in seed, run length or initialization")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    repeat_rng = np.random.default_rng(args.seed + 100_000)
    positions = 0
    games = 0
    updates = 0

    def count_positions(predictor, inputs):
        nonlocal positions
        if not predictor.training:
            positions += inputs[0].shape[0]

    teacher = deepcopy(model) if args.frozen else model
    with teacher.register_forward_pre_hook(count_positions):
        for cycle in range(1, args.cycles + 1):
            before = positions
            collected, trajectory = [], []
            root_coverage = []
            def observe(nodes, played, counts, keys, samples):
                root_coverage.append(len(nodes[played[0]].explored_actions))
                played_keys = set(played)
                trajectory.extend(sample for key, sample in zip(keys, samples) if key in played_keys)

            # Whole games only. Keep the normal cycle size until the final cycle.
            for _ in range(args.games):
                collected.extend(self_play_trajectory(teacher, config, observe_game=observe))
                games += 1
                if args.interval and positions // args.interval > before // args.interval:
                    break
                if args.position_budget and positions >= args.position_budget:
                    break
            reached = bool(args.position_budget and positions >= args.position_budget)
            digest = None
            if args.frozen:
                fingerprint = sha256()
                for sample in collected:
                    for field in sample:
                        if field is None:
                            fingerprint.update(b"none")
                            continue
                        array = np.asarray(field)
                        fingerprint.update(str((array.shape, array.dtype.str)).encode())
                        fingerprint.update(array.tobytes())
                digest = fingerprint.hexdigest()
                if full is not None and digest != full[cycle - 1]["generated_digest"]:
                    raise RuntimeError(f"Frozen teacher targets differ at cycle {cycle}")
            samples = trajectory if args.arm in ("trajectory", "matched") else collected
            if args.arm == "no-outcome":
                samples = [sample._replace(on_terminal_path=False) for sample in samples]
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
            saved = reached or cycle % args.every == 0 or cycle == args.cycles
            if args.interval:
                saved = reached or positions // args.interval > before // args.interval
            if saved:
                checkpoint(args.output, cycle, model)
            write_event(log, {
                "arm": args.arm, "seed": args.seed, "cycle": cycle, "checkpoint": saved,
                "positions": positions, "initialization": initialization, "games": games,
                "pilot": args.pilot,
                "comparisons": sum(int(s.policy_mask.sum() >= 2) for s in collected),
                "terminal_rows": sum(int(s.on_terminal_path) for s in collected),
                "generated_digest": digest, "generated_rows": len(collected), "played_rows": len(trajectory),
                "training_rows": unique_rows, "trained_rows": len(samples), "updates": updates,
                "cycle_updates": len(observed_steps), "root_actions_explored": float(np.mean(root_coverage)),
                **losses,
            })
            if reached:
                return
    if args.position_budget:
        raise RuntimeError("Cycle limit reached before position budget")


def train_alpha(args, model, upstream, log):
    import jax.numpy as jnp
    from open_spiel.python.algorithms.alpha_zero import alpha_zero, replay_buffer, utils
    from open_spiel.python.algorithms.alpha_zero.evaluator import AlphaZeroEvaluator
    from open_spiel.python.utils.file_logger import FileLogger

    initialization = initial_digest(model)
    if args.interval:
        # Independent, predeclared targets let both learners start at once.
        reference = [dict(cycle=i, checkpoint=True, positions=i * args.interval)
                     for i in range(1, args.cycles + 1)]
    else:
        reference = read_cycles(args.reference)
        if len(reference) != args.cycles or any(
            r["seed"] != args.seed or r["initialization"] != initialization for r in reference
        ):
            raise ValueError("Full-tree reference differs in seed, run length or initialization")
    alpha = NativeLearner(upstream, BOARD)
    evaluator = AlphaZeroEvaluator(hex_game(), alpha)
    bots = tuple(mcts.MCTSBot(
        hex_game(), 1.41, args.alpha_simulations, evaluator, solve=False,
        random_state=np.random.RandomState(args.seed + i),
        child_selection_fn=mcts.SearchNode.puct_value, dirichlet_noise=(0.25, 1.0),
        dont_return_chance_node=True,
    ) for i in range(2))
    replay = replay_buffer.Buffer(8192)
    pending = games = updates = learner_steps = 0
    with FileLogger(str(args.output), "alpha_actor", True) as logger:
        for target in reference:
            collected = 0
            while alpha.positions < target["positions"]:
                trajectory = alpha_zero._play_game(logger, games + 1, hex_game(), bots, 1.0, 2)
                games += 1
                for state in trajectory.states:
                    replay.append(utils.TrainInput(
                        observation=jnp.asarray(hex_observation_nhwc(state.observation, BOARD)),
                        legals_mask=jnp.asarray(state.legals_mask, dtype=jnp.bool_),
                        policy=jnp.asarray(state.policy, dtype=jnp.float32),
                        value=jnp.asarray(trajectory.returns[0], dtype=jnp.float32),
                    ))
                collected += len(trajectory.states)
                pending += len(trajectory.states)
                if pending >= 2048:
                    steps = len(replay) // 128
                    for _ in range(steps):
                        losses = upstream.update(replay.sample(128))
                        if not all(np.isfinite(loss) for loss in vars(losses).values()):
                            raise RuntimeError("Nonfinite AlphaZero losses")
                    updates += steps
                    learner_steps += 1
                    pending = 0
                    # The upstream method also invalidates JIT caches. Only the search
                    # predictions depend on the previous weights.
                    evaluator._cache.clear()
            cycle = target["cycle"]
            if target["checkpoint"]:
                model.load_linen(upstream._state)
                verify_predictor(upstream, model.eval())
                checkpoint(args.output, cycle, model)
            write_event(log, {
                "arm": args.arm, "seed": args.seed, "cycle": cycle, "checkpoint": target["checkpoint"],
                "positions": alpha.positions, "target_positions": target["positions"],
                "initialization": initialization, "games": games, "generated_rows": collected,
                "replay_size": len(replay), "updates": updates, "learner_steps": learner_steps,
            })
    if updates == 0:
        if args.smoke:
            return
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
    for ply in sorted({BOARD, BOARD * 2, BOARD * 3}):
        added = 0
        while added < 12:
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
    if not args.cross_seed and full[0]["initialization"] != opposition[0]["initialization"]:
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
            if args.final_pair and row["cycle"] == full[-1]["cycle"]:
                anchor = other_anchors[-1]
            models = [model_for_hex(), model_for_hex()]
            if args.interval:
                if row["positions"] // args.interval != anchor["positions"] // args.interval:
                    raise ValueError("Mismatched budget intervals")
                if abs(anchor["positions"] - row["positions"]) > 0.01 * anchor["positions"]:
                    raise ValueError("Budget gap exceeds 1 percent")
            if args.equal_cycle:
                anchor = next(r for r in other_anchors if r["cycle"] == row["cycle"])
                if args.arm == "matched" and row["updates"] != anchor["updates"]:
                    raise ValueError("The checkpoint pair differs in cumulative optimizer updates")
            if args.final_only and row["cycle"] != full[-1]["cycle"]:
                continue
            for model, directory, entry in zip(models, (args.reference, args.comparison), (row, anchor)):
                model.load_state_dict(torch.load(
                    directory / f'cycle_{entry["cycle"]:03d}.pt', map_location="cpu", weights_only=True))
            evaluators = (ArenaEvaluator(models[0]), ArenaEvaluator(models[1], args.arm == "alpha"))
            budgets = (8,) if args.smoke else tuple(args.arena_budgets) if row["cycle"] == full[-1]["cycle"] else (args.arena_budgets[0],)
            for simulations in budgets:
                games = play_arena(evaluators, simulations, starts)
                write_event(log, {
                    "seed": args.seed, "opponent": args.arm, "simulations": simulations,
                    "full_cycle": row["cycle"], "opponent_cycle": anchor["cycle"],
                    "full_positions": row["positions"], "opponent_positions": anchor["positions"],
                    "full_wins": sum(r["full_win"] for r in games), "games": games,
                })


@torch.inference_mode()
def exact_diagnostics(args):
    """Compare checkpoint head predictions against minimax on held-out 4x4 states."""
    from evaluation.hex_solver import HexSolver

    solver = HexSolver(BOARD)
    rng = np.random.default_rng(77412)
    records = []
    for ply in (4, 6, 8, 10, 12):
        histories = set()
        while len(histories) < 48:
            state = HexState(BOARD)
            for _ in range(ply):
                if state.is_terminal():
                    break
                state = state.apply(int(rng.choice(state.get_legal_actions())))
            if state.is_terminal() or state.board.tobytes() in histories:
                continue
            histories.add(state.board.tobytes())
            values = solver.action_values(state)
            records.append((ply, state.encode(), values))
    with args.output.open("w", encoding="utf-8") as log:
        for checkpoint_path in [args.reference / "cycle_000.pt", *(
            args.reference / f'cycle_{row["cycle"]:03d}.pt'
            for row in read_cycles(args.reference) if row["checkpoint"]
        )]:
            model = model_for_hex().eval()
            model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
            for ply in (4, 6, 8, 10, 12):
                group = [(position, values) for depth, position, values in records if depth == ply]
                policy, value, outcome = model(torch.tensor(np.stack([position for position, _ in group])))
                ground_truth = torch.tensor([max(values.values()) for _, values in group])
                correct_moves = []
                for logits, (_, values) in zip(policy, group):
                    move = max(values, key=lambda action: logits[action].item())
                    correct_moves.append(values[move] == max(values.values()))
                write_event(log, {
                    "checkpoint": checkpoint_path.stem, "plies_played": ply, "positions": len(group),
                    "forced_win_fraction": (ground_truth > 0).float().mean().item(),
                    "value_brier": ((value.flatten().sigmoid() - (ground_truth > 0).float())**2).mean().item(),
                    "outcome_brier": ((outcome.flatten().sigmoid() - (ground_truth > 0).float())**2).mean().item(),
                    "optimal_move_rate": float(np.mean(correct_moves)),
                })


PILOTS = {
    "base": {},
    "uniform": {"visit_power": 0.0},
    "quarter": {"visit_power": 0.25},
    "threequarter": {"visit_power": 0.75},
    "sqrt": {"sqrt_visits": True},
    "bce": {"double_bce": True},
    "odds": {"temperature": 0.5},
    "refresh": {"refresh_graph": True},
    "mix": {"expansion_mix": 0.1},
}


def main():
    global BOARD, WIDTH, DEPTH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("train", "arena", "verify", "diagnostics"))
    parser.add_argument("--pilot", choices=PILOTS, default="base")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--interval", type=int, default=0)
    parser.add_argument("--position-budget", type=int, default=0)
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--board", type=int, default=5)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument("--alpha-simulations", type=int, default=40)
    parser.add_argument("--arena-budgets", type=int, nargs="+", default=(80, 40, 160))
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--equal-cycle", action="store_true")
    parser.add_argument("--final-pair", action="store_true")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--cross-seed", action="store_true")
    args = parser.parse_args()
    if args.position_budget and (args.position_budget < 0 or args.arm != "full" or args.operation != "train"):
        parser.error("--position-budget requires full training and a positive count")
    BOARD, WIDTH, DEPTH = args.board, args.width, args.depth
    if args.operation != "verify" and args.output is None:
        parser.error("--output is required")
    if args.operation == "diagnostics" and BOARD != 4:
        parser.error("Exact diagnostics require --board 4")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.operation == "diagnostics":
        exact_diagnostics(args)
    elif args.operation == "verify":
        model = model_for_hex().eval()
        upstream = upstream_model(args.seed)
        model.load_linen(upstream._state)
        verify_predictor(upstream, model)
    elif args.operation == "arena":
        evaluate_curves(args)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        upstream = upstream_model(args.seed)
        model = model_for_hex()
        model.load_linen(upstream._state)
        checkpoint(args.output, 0, model)
        with (args.output / "cycles.jsonl").open("w", encoding="utf-8") as log:
            if args.arm == "alpha":
                train_alpha(args, model, upstream, log)
            else:
                train_probzero(args, model, log)


if __name__ == "__main__":
    main()

