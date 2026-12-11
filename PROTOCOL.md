# ProbZero Hex confirmation protocol

## Primary comparison

Compare full-tree ProbZero with the OpenSpiel 2.0.2 Linen AlphaZero learner under the same cumulative self-play neural position budget. Keep ProbZero's current search, training targets, batch balancing, and no-replay setting. Use the converted OpenSpiel ResNet for ProbZero, with the same initial shared parameters and an independent outcome head. Record evaluated positions, search expansions, games, training rows, optimizer updates, and elapsed time separately. Use separate pilot seeds for tuning both methods.

For the 7×7 confirmation, use five paired training seeds (13579, 24680, 35791, 46802, 57913). Set the self-play budget after the 7×7 and 9×9 pilot runtime and model results are available. Fix the budget, model capacity, and checkpoint intervals before launching confirmation. Give both methods comparable access to pilot tuning.

## Evaluation

Use shared PUCT with 80 simulations as the primary evaluation and 40 and 160 as sensitivity checks. Freeze the test position list and a fixed opponent pool before confirmation. Include opening and nonterminal midgame positions and play each with both seat assignments. Use fixed opponents at several strengths to measure improvement over training. Report the endpoint and normalized learning-curve area over the common budget range. Match checkpoints by the logged position count, report budget gaps, and exclude points outside common support. Report direct head-to-head matches, opening and midgame strata, each training seed, and uncertainty at the training-seed level.

## Controls

Use same-cycle checkpoints for the exact optimizer-step control and verify actual cumulative step equality. Report this separately from the closest-position checkpoint comparison. Replay frozen-teacher self-play with initialized weights and pinned seeds, record position counts on the teacher, and hash generated data before sample selection so both training arms can be checked. Report historical frozen arena results with their original counter defect disclosed.

For 4×4 diagnostics, compare against exact minimax results and separately score positions where the side to move has both winning and losing legal moves. Report by ply and player and keep the per-seed results. The existing no-outcome ablation feeds an unsupervised outcome prediction into value bootstrapping. Interpret it as that joint condition. Use larger-board evidence before integrating any algorithm modification.

## Performance and scaling

Measure the OpenSpiel-shaped ProbZero model on Kaggle with fixed per-game seeds. Require agreement on generated rows, weights, masks, and training targets before choosing a cross-game inference width for confirmation. Report median end-to-end neural positions per second and memory alongside the model and hardware configuration. Keep GPU throughput separate from the fixed-position strength claim. Advance to multi-seed 9×9 and cross-game validation once the native 5×5 comparison and the 7×7 confirmation can be assessed.
