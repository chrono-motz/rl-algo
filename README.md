# ProbZero · Hex

**How much can an agent learn from the moves it considered but never played?**

ProbZero trains a Hex network from positions throughout its self-play search. A game might end after 17 moves, yet the search may have compared alternatives in hundreds of other positions. ProbZero keeps those comparisons, learns outcomes where it actually reached a terminal, and uses a separate value estimate to guide the next search.

This is the Python Hex implementation of [ProbZero for Othello](https://github.com/chrono-motz/ProbZero). The main experiment compares it with the OpenSpiel AlphaZero learner on the same board with a matched residual network and a similar number of neural position evaluations.

[How it works](#how-it-works) · [Run the comparison](#run-the-comparison) · [Results](#results) · [Code guide](#code-guide)

## How it works

### One search, two uses

During a game, ProbZero reuses the explored subtree after playing a move. It also keeps the original root so that training can revisit alternatives after the game. Different move orders that reach the same state can share a node. The resulting structure is a directed acyclic graph.

1. **Allocate search.** Send a batch of particles down the graph. Each particle represents a unit of search budget. Sample how many go to each explored child and how many go to a shared bucket for unexplored actions.
2. **Expand alternatives.** Spend the bucket on distinct new actions in descending prior order. Evaluate new nonterminal leaves together. Particles reaching a known terminal stop there and count toward visits at that terminal and along the path back to the root. They require no further network evaluation.
3. **Revise the policy.** Compare the explored children by their search values. Redistribute the probability mass already assigned to those actions. Unexplored actions retain their prior mass.
4. **Play and repeat.** Sample a move from the revised distribution restricted to explored actions. Advance the root and continue until the game ends.
5. **Extract training examples.** Walk the graph from the original root, visiting each node once. Keep evaluated nonterminal states that pass the visit threshold and have an explored child. The played trajectory is a subset of this data.

### Why three heads?

| Head | What teaches it | How the prediction is used |
|---|---|---|
| Policy | Relative search values of explored moves | Allocates future search and provides priors for play |
| Value | A backup initialized from outcome predictions, with exact results at terminal leaves | Compares children during search |
| Outcome | Results propagated only along paths that reached a terminal | Initializes the next value targets, including on incomplete branches |

The distinction between **search value** and **value target** is central. On a newly evaluated leaf, the search value starts from the value head and the training target starts from the outcome head. At a terminal both come from the game result. After play, a separate pass computes outcome labels using only terminal-connected children. It combines their results using search-derived weights and flips perspective at every move.

A newly discovered result can therefore teach the outcome head this cycle, influence the value targets in later self-play, and ultimately change the policy. Shared network features can also transfer information directly. There is no fixed number of cycles before the effect appears.

### A worked example

Suppose three legal moves have prior probabilities of 0.5, 0.3 and 0.2. Search has compared only the first two and their relative weights are now 1 to 3. Their combined mass stays at 0.8, so the revised policy is **0.2, 0.6, 0.2**.

The training loss compares the first two moves only. Their targets sum to 0.8, preserving the explored mass. The third move receives no direct policy loss. If only one move has been explored, the masked softmax is 1 and the policy gradient is zero. That position can still teach value or outcome. Counting rows alone overstates the number of useful move comparisons.

### Backup equations

For the standard Hex configuration, let $E$ be the explored actions, $m$ their combined prior mass, $v_a$ the child search logit, and $t_a$ the child value-target logit. All logits use the side-to-move perspective. The relative weights over $E$ are

$$
w_a = \operatorname{softmax}_{a \in E}(-v_a / \tau), \qquad \pi'_a = m w_a.
$$

With network logits $v_{net}$ and $z_{net}$ for value and outcome, the two backups are

$$
\tanh(v) = (1-m)\tanh(v_{net}) - m\sum_{a\in E}w_a\tanh(v_a)
$$

$$
\tanh(t) = (1-m)\tanh(z_{net}) - m\sum_{a\in E}w_a\tanh(t_a).
$$

The minus sign changes player perspective. The implementation uses a clamped inverse hyperbolic tangent to return to logits. The post-game outcome pass recomputes weights over terminal-connected children alone.

The [C++ version](https://github.com/chrono-motz/ProbZero/blob/main/src/mcts.cpp) uses win/draw/loss distributions and a different move weighting rule. The Hex softmax is a preference estimate. Its calibration as a probability of optimality is an open question.

### Training

- The trainer uses masked policy cross-entropy and binary cross-entropy with logits for value and outcome. The standard configuration maps target logits through sigmoid for training and uses tanh for search. The experimental `binary_hex_targets` option stays off.
- Each sample carries its visit weight. Policy and value weights are normalized by the batch mean. Outcome loss is normalized by the total weight of terminal-connected samples in that batch.
- The sampler reserves a random short final batch when necessary. It assigns the remaining samples from heaviest to lightest to the lightest full-size batch with room. Each row is used once per epoch.
- The full-tree experiment trains for one epoch on each cycle's new games. Its temporary buffer is discarded after the cycle. AlphaZero retains its replay buffer.

## Run the comparison

Use **`evaluation.native_study`** to reproduce the matched experiment. The older `main.py` entry point uses a different network and defaults, including replay. The two checkpoint formats are different.

### Install and verify

The tested CPU environment uses Linux, Python 3.11 and OpenSpiel 2.0.2. Run from the repository root in Bash.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_aqua.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
python -m unittest discover -s tests -v
python -m evaluation.native_study verify --board 5
```

The verification checks legal game trajectories, board planes, head shapes, and agreement between OpenSpiel and the PyTorch model on policy and value predictions. It checks inference parity. The two learners have different training objectives.

### Smoke test

Use a fresh output directory for each run. The following short test exercises the pipeline with four cycles and a small arena. It cannot measure final playing strength.

```bash
python -m evaluation.native_study train --board 5 --arm full --cycles 4 --games 20 --every 2 --output smoke/full
python -m evaluation.native_study train --board 5 --arm alpha --cycles 4 --every 2 --reference smoke/full --output smoke/alpha
python -m evaluation.native_study arena --arm alpha --smoke --reference smoke/full --comparison smoke/alpha --output smoke/arena.jsonl
```

### Full experiment

The following commands train one pair. A full run is CPU-intensive. The [GitHub Actions workflow](.github/workflows/hex5-corrected-planes.yml) runs the five seeds independently.

```bash
seed=12345
out="runs/hex5/$seed"
python -u -m evaluation.native_study train --arm full --seed "$seed" --output "$out/full"
python -u -m evaluation.native_study train --arm alpha --seed "$seed" --reference "$out/full" --output "$out/alpha"
python -u -m evaluation.native_study arena --arm alpha --seed "$seed" --reference "$out/full" --comparison "$out/alpha" --output "$out/arena.jsonl"
```

Each training directory contains `cycles.jsonl` and `cycle_*.pt` model weights. The weights support evaluation. Exact training continuation would also need optimizer, replay and random state. The arena file records the paired budgets, move histories for the starting positions, seats and results.

### What is matched?

| Setting | ProbZero | AlphaZero |
|---|---|---|
| Game | 5×5 Hex, no swap | Same |
| Input | Two absolute stone planes and an empty plane, arranged as 5×5×3 | Same |
| Backbone | PyTorch port of the OpenSpiel ResNet, 64 channels, 4 residual blocks | OpenSpiel Linen ResNet, same initial shared parameters |
| Heads | Policy, value and an independent copy of the value architecture for outcome | Policy and value |
| Self-play | 16 particles × 10 batches per move, 20 games per cycle | OpenSpiel PUCT, 40 simulations per move, play whole games until the position target is reached |
| Training | Adam, batch 256, visit weighting, no replay across cycles | OpenSpiel update, batch 128, replay capacity 8,192, learn after collecting at least 2,048 rows |
| Evaluation | Shared PUCT, both seats, value and policy only | Same |

Both networks use a two-channel policy projection and a one-channel value projection, each followed by a 64-unit hidden layer. The outcome head has its own weights. The arena converts ProbZero's side-to-move values and AlphaZero's player-zero values to the same perspective.

The [driver](evaluation/native_study.py) uses OpenSpiel's game generation, replay and learner update inside a custom sequential loop. It transposes OpenSpiel's planes-first observations for both inference and replay. The budget counts **neural positions evaluated during self-play**, including individual rows in a ProbZero batch and cache misses for AlphaZero. It does not equalize wall time, optimizer steps, unique states, games or total compute.

## Results

[Corrected 5×5 experiment](https://github.com/chrono-motz/rl-algo/actions/runs/48798258742) · [Source at e484555](https://github.com/chrono-motz/rl-algo/tree/e484555551f1bf9c68477f50c39524df4251558d)

That experiment excluded known terminal children from particle routing. To reproduce the tables below, use commit `e484555`. The current version restores terminal revisits.

Five paired seeds trained for 100 ProbZero cycles, about five million neural evaluations per learner per seed. Each checkpoint used 25 one-move openings and 36 sampled midgames, with both seat assignments per position. The primary arena used 80 PUCT simulations per move.

| Cycle | ProbZero wins | Win rate |
|---:|---:|---:|
| 5 | 255 / 610 | 41.8% |
| 10 | 160 / 610 | 26.2% |
| 25 | 161 / 610 | 26.4% |
| 50 | 177 / 610 | 29.0% |
| 75 | 186 / 610 | 30.5% |
| 90 | 279 / 610 | 45.7% |
| 95 | 304 / 610 | 49.8% |
| 100 | 320 / 610 | 52.5% |

| Seed | 40 simulations | 80 simulations | 160 simulations |
|---:|---:|---:|---:|
| 12345 | 73 | 72 | 72 |
| 23456 | 49 | 41 | 44 |
| 34567 | 92 | 94 | 93 |
| 45678 | 67 | 65 | 58 |
| 56789 | 52 | 48 | 43 |
| **Cycle 100 total** | **333 / 610** | **320 / 610** | **310 / 610** |

ProbZero trailed for most of training and finished close to even. Three of five seeds finished above 50% at 80 simulations. The 610 games share five trained model pairs and repeated starting positions. They do not establish a reliable advantage or faster learning.

### What the controls say

An [earlier 5×5 evaluation](https://github.com/chrono-motz/rl-algo/actions/runs/48741211084) found 686 wins in 890 games for full-tree ProbZero against a trajectory-only ProbZero control with equal optimizer steps. The control repeats played positions to match training volume. Both agents generated their own games. This tests the training strategies together with their effects on later self-play. That study used the older network and an adapted AlphaZero baseline.

To isolate information from identical searches, the driver supports `--frozen` with `full` and `matched` training. It hashes generated samples before filtering. Use `--equal-cycle` in the matched arena to check cumulative optimizer steps. Earlier frozen runs had a teacher counting error. The [confirmation protocol](PROTOCOL.md) describes the controls and larger-board work still needed.

## Code guide

| File | Responsibility |
|---|---|
| [hex/game.py](hex/game.py) | Hex rules, state encoding and legal moves |
| [probzero/node.py](probzero/node.py) | Node state, parent links and explored actions |
| [probzero/search.py](probzero/search.py) | Particle routing, leaf evaluation and both backups |
| [training/self_play.py](training/self_play.py) | Game loop, terminal-path labels and sample extraction |
| [training/batch_sampler.py](training/batch_sampler.py) | Visit-weight balancing |
| [training/trainer.py](training/trainer.py) | Masked policy, value and outcome losses |
| [evaluation/openspiel_resnet.py](evaluation/openspiel_resnet.py) | Observation conversion, parameter transfer and inference |
| [evaluation/native_study.py](evaluation/native_study.py) | Matched training, controls, checkpoints and common arena |
| [evaluation/hex_solver.py](evaluation/hex_solver.py) | Exact small-board diagnostics |
| [tests](tests) | Search, solver and training-target checks |

The root-level patch files, older workflows and [training notes](train_eval_info.txt) document earlier experiments. For the original design and software citation, see [ProbZero on Zenodo](https://doi.org/10.5281/zenodo.18701250).
