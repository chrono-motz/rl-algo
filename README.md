# ProbZero for Hex

ProbZero is an experimental self-play reinforcement learning system. It trains from eligible positions across the search graph, including positions outside the played line. Its search distributes particles among moves, updates move preferences from child values, and learns separate outcome and value estimates.

This repository is the PyTorch implementation for Hex. The [original C++ ProbZero repository](https://github.com/chrono-motz/ProbZero) implements Othello and describes the ideas that motivated this port.

## How it works

1. **Search with particles.** Each round allocates particles among previously evaluated moves and a bucket for unexplored moves. New leaves are evaluated in a neural-network batch. Transpositions share a search node. Known terminal children stay available for backups and move selection, and later rounds spend particles on branches that can yield new information.
2. **Update the search policy.** At a partially explored node, the search redistributes the explored probability mass using a softmax of the child search values from the parent's perspective. Unexplored moves retain their prior mass. The Hex baseline uses a scalar approximation to the original Othello action-weight calculation.
3. **Build two value estimates.** The outcome head learns from terminal outcomes propagated through connected parts of the graph. The value head guides search. With outcome-to-value bootstrapping enabled, a separate backup seeded by the outcome head supplies its training targets.
4. **Train on the graph.** Eligible nonterminal positions contribute visit-weighted examples. Explored-action masking restricts policy supervision to evaluated actions. Balanced minibatches distribute sample weight across batches.

```mermaid
flowchart LR
    A["Self-play positions"] --> B["Particle search"]
    B --> C["Search graph and terminal outcomes"]
    C --> D["Policy, value, and outcome targets"]
    D --> E["Train the shared network"]
    E --> B
```

## Quick start

Use Python 3.11. Install a PyTorch build appropriate for your hardware, then install the dependencies.

```bash
python -m pip install -r requirements.txt
```

Run one small CPU training cycle with the research settings. The current research configuration uses 64 trunk channels, four residual blocks, 16 head channels, 16 particles, ten search rounds, and a training batch size of 256. The smoke command reduces the game count to two.

```bash
python main.py train --board-size 4 --device cpu --cycles 1 --games 2 --channels 64 --res-blocks 4 --head-channels 16 --particles 16 --batches 10 --no-buffer --outcome-value-bootstrap --normalize-outcome-weights --explored-policy-targets --balance-batch-weights --checkpoint-dir checkpoints/smoke
```

Play against the saved checkpoint or test two checkpoints using native ProbZero search. Use the board size that matches the checkpoints.

```bash
python main.py play --board-size 4 --device cpu --model checkpoints/smoke/model_latest.pt
python main.py bot-vs-bot --board-size 4 --device cpu --model1 checkpoints/smoke/model_cycle_0.pt --model2 checkpoints/smoke/model_latest.pt
```

`python main.py train --help` lists the full options. Use `--resume` with the same model and training settings and set `--cycles` to the desired final cycle. Resume restores model and optimizer state. RNG state and the contents of an optional replay buffer are outside the checkpoint.

## Research benchmarks

| Experiment | What it measures |
| --- | --- |
| [4×4 terminal routing](https://github.com/chrono-motz/rl-algo/actions/runs/48579889561) | The corrected routing won 59.4% of games across checkpoint pairs within 5% of the same self-play evaluation budget. The three-seed result was 48–48 at cycle 100. |
| [4×4 frozen self-play](https://github.com/chrono-motz/rl-algo/actions/runs/48577720037) | Full-tree training lowered minimax value error in 10 of 12 seed/checkpoint comparisons with the matched optimizer-step control. |
| [4×4 common PUCT](https://github.com/chrono-motz/rl-algo/actions/runs/48619426655) | Full tree won 56/96 at the cycle-10 checkpoint and 48/96 at cycle 100 against the matched-step control at 80 simulations per move. |
| [5×5 independent training](https://github.com/chrono-motz/rl-algo/actions/runs/48624031488) | A five-seed comparison of full-tree ProbZero, two trajectory controls, and architecture-matched OpenSpiel AlphaZero. |

The frozen-data experiments measure one additional learner cycle from saved checkpoints. The independent-training experiment lets each method generate its own self-play data throughout training. The OpenSpiel baseline uses its search and replay schedule with a shared PyTorch architecture. These experiments compare specific settings on small Hex boards.

Run the frozen-data benchmark locally or install the extra dependencies for OpenSpiel evaluation and the 5×5 runner.

```bash
python -m evaluation.frozen_self_play --output runs/frozen-hex --games 2 --positions-per-ply 2
python -m pip install -r requirements-benchmark.txt
python -m evaluation.frozen_puct --help
python -m evaluation.hex5_longitudinal --help
```

The pinned OpenSpiel benchmark environment has been exercised on Linux with Python 3.11. The exact solver in this repo covers boards up to 4×4. [Historical training notes](train_eval_info.txt) record earlier configurations and internal evaluations.

## Code layout

| Path | Responsibility |
| --- | --- |
| [`hex/`](hex/) | Board rules, legal actions, connectivity, and input encoding |
| [`probzero/`](probzero/) | Search nodes, particle routing, leaf evaluation, and backups |
| [`network/`](network/) | Shared residual network with policy, value, and outcome heads |
| [`training/`](training/) | Self-play, target extraction, weighted training, and worker orchestration |
| [`evaluation/`](evaluation/) | Exact 4×4 labels, native matches, and research comparisons |
| [`tests/`](tests/) | Regression tests for search and training targets |

## Shared inference across games

Use `--inference-games K` to collect the next search frontier from up to K live games. One model evaluates all active leaves together, then each game backs up its own graph. A group can finish with fewer games than K. The final group handles any remaining games. Memory usage grows with the number of live search graphs.

```bash
python main.py train --board-size 5 --device cuda --inference-games 4 --games 20 --cycles 100 --particles 16 --batches 10 --head-channels 16 --no-buffer --outcome-value-bootstrap --normalize-outcome-weights --explored-policy-targets --balance-batch-weights --checkpoint-dir checkpoints/shared
```

| Setting | Behavior |
| --- | --- |
| `--inference-games 0` (default) | Synchronous self-play using the original NumPy random stream |
| `--inference-games 1` | One game at a time, using an independent seed for each game |
| `--inference-games 4` | Up to four games per model call with the same per-game seed scheme |
| `--multi-worker` | Separate model copies in worker processes on one GPU. Set `--games` equal to `--workers`. Use this mode separately from shared inference. |

### Benchmark the inference batch size

Compare widths starting at **1** to pair games by seed, cycle, and game index. The benchmark uses a fixed initialized network, warms up each width, and prints one JSON record per repeat. It measures self-play time including target extraction, evaluated positions, network calls, batch occupancy, and peak allocated CUDA memory. Compare position and sample counts alongside throughput. Small numerical differences between batch sizes can change stochastic play.

```bash
python -m evaluation.benchmark_inference --device cuda --games 8 --widths 1 2 4 8 --repeats 3
python -m evaluation.benchmark_inference --device cpu --games 4 --widths 1 4 --repeats 1
python -m unittest discover -s tests -v
```

On this branch, fully explored nodes assign exactly 100% of the probability mass to their children. This prevents rounding error in the unexplored mass from distorting backups near forced outcomes. The earlier benchmark runs use their original search code.

The shared path currently advances each group one search round at a time. CPU game logic runs in a single process. The regression test checks the training samples and their order with a deterministic model across uneven groups. GPU throughput still needs validation on CUDA hardware.
