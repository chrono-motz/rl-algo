"""Generate a frozen Hex search dataset and compare supervision on fixed positions."""

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch

from config import Config
from evaluation.hex_solver import HexSolver
from hex.game import HexState
from network.model import ProbZeroNet
from training.self_play import self_play_trajectory
from training.trainer import ReplayBuffer, train_network


def position_key(state):
    board = state.board
    return min(board.tobytes(), board[::-1, ::-1].tobytes())


def evaluation_positions(solver, excluded, seed, per_ply):
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    seen = set(excluded)
    losing = []
    depths = range(4, 13)
    for _ in range(50_000):
        depth = min(depths, key=lambda ply: len(buckets[ply]))
        if len(buckets[depth]) >= per_ply:
            if len(losing) >= per_ply:
                return [row for ply in depths for row in buckets[ply]] + losing
            depth = int(rng.choice(list(depths)))
        state = HexState(4)
        for _ in range(depth):
            state = state.apply(int(rng.choice(state.get_legal_actions())))
            if state.is_terminal():
                break
        if state.is_terminal() or position_key(state) in seen:
            continue
        seen.add(position_key(state))
        values = solver.action_values(state)
        if len(set(values.values())) == 2 and len(buckets[depth]) < per_ply:
            buckets[depth].append((state, values))
        elif max(values.values()) == -1 and len(losing) < per_ply:
            losing.append((state, values))
    raise RuntimeError("Could not fill the evaluation set")


def optimal_mass(policy, values):
    return sum(float(policy[a]) for a, value in values.items()
               if value == max(values.values()))


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    policy, value, outcome = model(torch.tensor(np.stack([s.encode() for s, _ in rows])))
    probabilities = policy.masked_fill(
        ~torch.tensor(np.stack([s.board.reshape(-1) == 0 for s, _ in rows])),
        -torch.inf,
    ).softmax(dim=1).numpy()
    mixed = [(p, v) for p, (_, v) in zip(probabilities, rows) if len(set(v.values())) > 1]
    exact_value = np.asarray([max(v.values()) for _, v in rows])
    return {
        "optimal_mass": float(np.mean([optimal_mass(p, v) for p, v in mixed])),
        "optimal_top1": float(np.mean([v[int(p.argmax())] == 1 for p, v in mixed])),
        "value_mse": float(np.mean((value.flatten().tanh().numpy() - exact_value) ** 2)),
        "outcome_mse": float(np.mean((outcome.flatten().tanh().numpy() - exact_value) ** 2)),
    }


@torch.no_grad()
def greedy_arena(candidate, reference):
    """Swap sides for each forced opening and compare the raw policies."""
    candidate.eval()
    reference.eval()
    wins = 0
    for opening in range(16):
        for side in (0, 1):
            state = HexState(4).apply(opening)
            while not state.is_terminal():
                player = candidate if state.current_player == side else reference
                logits, _, _ = player(torch.from_numpy(state.encode()).unsqueeze(0))
                action = max(state.get_legal_actions(), key=lambda a: float(logits[0, a]))
                state = state.apply(action)
            wins += int(state.get_outcome() == (1 if state.current_player == side else -1))
    return {"wins": wins, "games": 32}


def freeze(model, config, solver, games):
    snapshots, played_samples, full_samples = [], [], []
    diagnostic = defaultdict(list)
    excluded = set()

    def observe(nodes, played, counts, keys, samples):
        played_keys = set(played)
        rows = []
        for key, sample in zip(keys, samples):
            node = nodes[key]
            state = node.state
            values = solver.action_values(state)
            edge = np.array([counts.get((key, a), 0) for a in range(16)])
            explored = node.explored_actions
            if len(set(values.values())) > 1 and len(explored) >= 2 and edge.sum():
                mass = sample.search_policy.sum()
                if mass > 0:
                    visits = int(sample.weight)
                    bucket = next((limit for limit in (2, 5, 10, 20, 50) if visits <= limit), 51)
                    diagnostic[(bucket, state.move_count, len(explored))].append((
                        optimal_mass(sample.search_policy / mass, values),
                        optimal_mass(edge / edge.sum(), values),
                        int(any(values[a] == 1 for a in explored)),
                        ((np.tanh(sample.value_logit) - max(values.values())) ** 2),
                    ))
            if key in played_keys:
                played_samples.append(sample)
            rows.append(edge)
        snapshots.append({
            "played": played, "keys": keys, "samples": samples, "edge_counts": rows,
            "nodes": {
                key: {
                    "board": node.state.board, "player": node.state.current_player,
                    "children": {a: child.state.hash() for a, child in node.children.items()},
                    "evaluated": node.is_instantiated, "terminal": node.is_terminal,
                    "terminal_path": node.on_terminal_path, "visits": node.visits,
                    "policy": node.prior, "search_value": node.v, "network_value": node.v_net,
                    "network_outcome": node.z_net, "outcome_target": node.z,
                    "value_target": node.v_target,
                } for key, node in nodes.items() if node.is_instantiated
            },
        })
        excluded.update(position_key(node.state) for node in nodes.values() if node.is_instantiated)

    for _ in range(games):
        full_samples.extend(self_play_trajectory(model, config, observe_game=observe))
    summaries = [
        dict(visit_bucket_upper=key[0] if key[0] != 51 else None, ply=key[1],
             explored_actions=key[2], positions=len(rows),
             **dict(zip(("optimal_mass", "allocation_optimal_mass", "optimal_action_covered",
                         "value_target_mse"), map(float, np.mean(rows, axis=0)))))
        for key, rows in sorted(diagnostic.items())
    ]
    return snapshots, played_samples, full_samples, excluded, summaries


def train_copy(model, optimizer, config, samples, seed):
    torch.manual_seed(seed)
    copy = deepcopy(model)
    copy_optimizer = torch.optim.Adam(copy.parameters(), lr=config.learning_rate,
                                       weight_decay=config.weight_decay)
    copy_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    buffer = ReplayBuffer(len(samples))
    buffer.add_samples(samples)
    train_network(copy, buffer, config, copy_optimizer)
    return copy


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = Config(board_size=4, num_particles=16, num_batches=10, num_res_blocks=4,
                    num_channels=64, head_channels=16, use_replay_buffer=False, device="cpu",
                    outcome_value_bootstrap=True, normalize_outcome_weights=True,
                    explored_policy_targets=True, balance_batch_weights=True,
                    batch_size=args.batch_size)
    model = ProbZeroNet(4, num_channels=64, num_res_blocks=4, head_channels=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    args.output.mkdir(parents=True, exist_ok=False)
    solver = HexSolver()
    games, played, full, excluded, diagnostics = freeze(model, config, solver, args.games)
    holdout = evaluation_positions(solver, excluded, args.seed + 1, args.positions_per_ply)
    steps = ceil(len(full) / config.batch_size)
    if not played or not full:
        raise RuntimeError("Self-play produced no eligible samples")
    replay_rng = np.random.default_rng(args.seed + 2)
    repeated = [played[i] for i in replay_rng.permutation(len(played))]
    target_size = len(full)
    order = replay_rng.integers(len(played), size=max(0, target_size - len(repeated)))
    repeated.extend(played[i] for i in order)
    arms = {"played": played, "full": full, "played_matched_steps": repeated}
    arms.update({f"visits_ge_{n}": [s for s in full if s.weight >= n] for n in (3, 5, 10)})
    edge_targets, search_targets, no_outcome = [], [], []
    for game in games:
        for key, sample, counts in zip(game["keys"], game["samples"], game["edge_counts"]):
            counts = counts * sample.policy_mask
            mass = sample.search_policy.sum()
            policy = counts * (mass / counts.sum()) if counts.sum() else sample.search_policy
            edge_targets.append(sample._replace(search_policy=policy))
            search = sample._replace(value_logit=game["nodes"][key]["search_value"])
            search_targets.append(search)
            no_outcome.append(search._replace(on_terminal_path=False))
    arms.update(edge_allocation_policy=edge_targets, search_value_target=search_targets,
                search_value_without_outcome_loss=no_outcome)
    torch.save({"config": asdict(config), "seed": args.seed, "games": games,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "holdout": [(s.board, s.current_player, v) for s, v in holdout]},
               args.output / "frozen.pt")
    report = {"seed": args.seed, "games": args.games, "holdout_positions": len(holdout),
              "before": evaluate(model, holdout), "arms": {}, "target_quality": diagnostics}
    trained_arms = {}
    for name, samples in arms.items():
        if not samples:
            continue
        trained = train_copy(model, optimizer, config, samples, args.seed + 3)
        report["arms"][name] = {"samples": len(samples), "optimizer_steps": ceil(len(samples) / config.batch_size),
                                **evaluate(trained, holdout)}
        trained_arms[name] = trained
        torch.save(trained.state_dict(), args.output / f"{name}.pt")
    report["full_vs_played_greedy"] = greedy_arena(trained_arms["full"], trained_arms["played"])
    report["full_vs_matched_greedy"] = greedy_arena(trained_arms["full"], trained_arms["played_matched_steps"])
    assert report["arms"]["played_matched_steps"]["optimizer_steps"] == steps
    (args.output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "target_quality"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--positions-per-ply", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
