"""Score three-head Hex4 checkpoints on fixed, exact positions."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from evaluation.hex_solver import HexSolver
from evaluation.openspiel_resnet import OpenSpielHexResNet
from hex.game import HexState


def positions():
    rng = np.random.default_rng(77412)
    solver = HexSolver(4)
    for ply in range(6, 14):
        seen = set()
        while len(seen) < 128:
            state = HexState(4)
            for _ in range(ply):
                if state.is_terminal():
                    break
                state = state.apply(int(rng.choice(state.get_legal_actions())))
            key = state.board.tobytes()
            if state.is_terminal() or key in seen:
                continue
            seen.add(key)
            values = solver.action_values(state)
            yield ply, state.encode(), [values.get(i, 0) for i in range(16)]


@torch.inference_mode()
def score(directory):
    plies, inputs, outcomes = zip(*positions())
    x = torch.tensor(np.stack(inputs), dtype=torch.float32)
    y = torch.tensor(outcomes)
    win = y.eq(1)
    mixed = win.any(1) & y.eq(-1).any(1)
    truth = win.any(1).float()
    model = OpenSpielHexResNet((4, 4, 3), 4, 64, 4).eval()
    with (directory / 'scores.jsonl').open('w') as out:
        for path in sorted(directory.glob('cycle_*.pt')):
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            logits, value, outcome = model(x)
            policy = logits.masked_fill(y.eq(0), -torch.inf).softmax(1)
            mass = (policy * win).sum(1)
            best = win.gather(1, policy.argmax(1, keepdim=True)).float().flatten()
            for ply in [None, *range(6, 14)]:
                group = torch.ones_like(mixed) if ply is None else torch.tensor(plies).eq(ply)
                choice = group & mixed
                row = dict(checkpoint=path.stem, ply=ply, mixed=int(choice.sum()),
                           top1=float(best[choice].mean()), winning_mass=float(mass[choice].mean()))
                for name, head in [('value', value), ('outcome', outcome)]:
                    prob = (2 * head.flatten()).sigmoid()
                    row[name + '_brier'] = float((prob[group] - truth[group]).square().mean())
                line = json.dumps(row, allow_nan=False)
                print(line, file=out)
                if ply is None:
                    print(line)


if __name__ == '__main__':
    score(Path(sys.argv[1]))
