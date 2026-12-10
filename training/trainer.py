"""
ProbZero Training Pipeline.

Implements:
- Phase 5: TrainNetwork (decoupled loss with policy CE, value BCE, outcome BCE)
- SynchronousTrainingLoop (iterative self-play → train cycle)
"""

import os
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple
from collections import deque
from random import Random

from config import Config
from network.model import ProbZeroNet
from training.batch_sampler import WeightBalancedBatchSampler
from training.self_play import TrainingSample, self_play_trajectory, shared_self_play


# ── Replay Buffer Dataset ────────────────────────────────────────────────────

class ReplayBuffer(Dataset):
    """
    Replay buffer storing TrainingSamples as a deque with max capacity.
    Implements torch Dataset for DataLoader integration.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)

    def add_samples(self, samples: List[TrainingSample]):
        """Add a batch of training samples to the buffer."""
        self.buffer.extend(samples)

    def __len__(self) -> int:
        return len(self.buffer)

    def __getitem__(self, idx: int) -> Tuple:
        sample = self.buffer[idx]
        policy_mask = sample.policy_mask if sample.policy_mask is not None else sample.legal_mask
        return (
            torch.tensor(sample.state_encoding, dtype=torch.float32),
            torch.tensor(sample.search_policy, dtype=torch.float32),
            torch.tensor(sample.value_logit, dtype=torch.float32),
            torch.tensor(sample.outcome_logit, dtype=torch.float32),
            torch.tensor(sample.weight, dtype=torch.float32),
            torch.tensor(policy_mask, dtype=torch.float32),
            torch.tensor(float(sample.on_terminal_path), dtype=torch.float32),
        )


# ── Phase 5: Network Training ───────────────────────────────────────────────

def train_network(
    model: ProbZeroNet,
    replay_buffer: ReplayBuffer,
    config: Config,
    optimizer: torch.optim.Optimizer,
) -> dict:
    """
    Phase 5: Train the neural network on the replay buffer.

    Decoupled loss function:
    - Policy: Cross-Entropy over masked logits
    - Value:  Binary Cross-Entropy in probability space (sigmoid)
    - Outcome: BCE, applied ONLY on terminal-path samples

    Args:
        model: The ProbZeroNet to train.
        replay_buffer: Buffer of TrainingSamples.
        config: Hyperparameters.
        optimizer: PyTorch optimizer.

    Returns:
        Dictionary of averaged losses for logging.
    """
    device = config.resolve_device()
    model.to(device)
    model.train()

    if len(replay_buffer) == 0:
        return {"policy_loss": 0, "value_loss": 0, "outcome_loss": 0, "total_loss": 0}

    if config.balance_batch_weights:
        seed = torch.randint(0, 2**32, ()).item()
        batch_sampler = WeightBalancedBatchSampler(
            (sample.weight for sample in replay_buffer.buffer),
            config.batch_size,
            Random(seed),
        )
        dataloader = DataLoader(replay_buffer, batch_sampler=batch_sampler, num_workers=0)
    else:
        dataloader = DataLoader(
            replay_buffer,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
        )

    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_outcome_loss = 0.0
    total_loss_accum = 0.0
    num_batches = 0

    for epoch in range(config.epochs_per_cycle):
        for batch in dataloader:
            (states, target_policies, target_values, target_outcomes,
             weights, masks, is_terminal_path) = [b.to(device) for b in batch]

            # Forward pass
            pred_policy, pred_value, pred_outcome = model(states)
            pred_value = pred_value.squeeze(-1)      # (batch,)
            pred_outcome = pred_outcome.squeeze(-1)   # (batch,)

            batch_size = states.shape[0]

            # ── Normalize sample weights within the batch ────────────────
            w_mean = weights.mean().clamp(min=1e-8)
            w_hat = weights / w_mean  # (batch,)

            # ── Policy Loss: Cross-Entropy over masked logits ────────────
            excluded_moves = masks < 0.5
            masked_logits = pred_policy.clone()
            masked_logits[excluded_moves] = float('-inf')

            # Cross-entropy: -Σ π(a) · log(softmax(p̂_a))
            log_probs = F.log_softmax(masked_logits, dim=-1)
            # Use nan_to_num to handle 0 * -inf = NaN at illegal positions
            L_policy = -(target_policies * log_probs).nan_to_num(0.0).sum(dim=-1)  # (batch,)

            # Weighted policy loss
            policy_loss = (w_hat * L_policy).sum() / batch_size

            # ── Value Loss: Binary Cross-Entropy ─────────────────────────
            # Map targets to probability space, use logits-based BCE for
            # numerical stability (handles extreme logit values gracefully)
            # sigmoid(2x) = (1 + tanh(x)) / 2 in the binary Hex representation.
            logit_scale = 2.0 if config.binary_hex_targets else 1.0
            p_v = torch.sigmoid(logit_scale * target_values)

            # F.binary_cross_entropy_with_logits is stable: it uses
            # log-sum-exp internally instead of log(sigmoid(x))
            L_value = F.binary_cross_entropy_with_logits(
                logit_scale * pred_value, p_v, reduction='none'
            )  # (batch,)

            value_loss = (w_hat * L_value).sum() / batch_size

            # ── Outcome Loss: BCE (only terminal-path samples) ───────────
            p_z = torch.sigmoid(logit_scale * target_outcomes)

            L_outcome = F.binary_cross_entropy_with_logits(
                logit_scale * pred_outcome, p_z, reduction='none'
            )  # (batch,)

            # Apply only to terminal-path samples
            if config.normalize_outcome_weights:
                valid_weights = weights * is_terminal_path
                outcome_loss = (valid_weights * L_outcome).sum() / valid_weights.sum().clamp(min=1e-8)
            else:
                num_terminal = is_terminal_path.sum().clamp(min=1e-8)
                outcome_loss = (w_hat * is_terminal_path * L_outcome).sum() / num_terminal

            # ── Total Loss ───────────────────────────────────────────────
            total_loss = policy_loss + value_loss + outcome_loss

            # ── Optimize ─────────────────────────────────────────────────
            optimizer.zero_grad()
            total_loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            # Logging
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_outcome_loss += outcome_loss.item()
            total_loss_accum += total_loss.item()
            num_batches += 1

    # Average losses
    if num_batches > 0:
        return {
            "policy_loss": total_policy_loss / num_batches,
            "value_loss": total_value_loss / num_batches,
            "outcome_loss": total_outcome_loss / num_batches,
            "total_loss": total_loss_accum / num_batches,
        }
    return {"policy_loss": 0, "value_loss": 0, "outcome_loss": 0, "total_loss": 0}


# ── Synchronous Training Loop ────────────────────────────────────────────────

class SynchronousTrainingLoop:
    """
    Main training loop: iterates between self-play data generation
    and network training.

    Cycle:
        1. Generate G games of self-play data
        2. Add data to replay buffer
        3. Train network for E epochs on buffer
        4. Log metrics and save checkpoints
    """

    def __init__(self, config: Config):
        self.config = config
        self.device = config.resolve_device()

        # Initialize model
        self.model = ProbZeroNet(
            board_size=config.board_size,
            num_channels=config.num_channels,
            num_res_blocks=config.num_res_blocks,
            head_channels=config.head_channels,
        ).to(self.device)

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Replay buffer
        self.replay_buffer = (
            ReplayBuffer(config.replay_buffer_size)
            if config.use_replay_buffer else None
        )

        # Checkpoint directory
        os.makedirs(config.checkpoint_dir, exist_ok=True)

        # Metrics history
        self.loss_history: List[dict] = []
        self.checkpoint_every = int(getattr(config, "checkpoint_every", 10))
        self.resume = bool(getattr(config, "resume", False))
        self.start_cycle = 1

        if not self.resume:
            initial_checkpoint = {
                'cycle': 0,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'config': self.config,
                'loss_history': self.loss_history,
            }
            torch.save(
                initial_checkpoint,
                os.path.join(self.config.checkpoint_dir, "model_latest.pt"),
            )
            torch.save(
                initial_checkpoint,
                os.path.join(self.config.checkpoint_dir, "model_cycle_0.pt"),
            )

        if self.resume:
            latest_path = os.path.join(
                self.config.checkpoint_dir, "model_latest.pt"
            )
            if not os.path.exists(latest_path):
                raise FileNotFoundError(
                    f"--resume requested, but checkpoint does not exist: {latest_path}"
                )
            checkpoint = torch.load(
                latest_path, map_location=self.device, weights_only=False
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            if "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.loss_history = list(checkpoint.get("loss_history", []))
            self.start_cycle = int(checkpoint.get("cycle", 0)) + 1


    def run(self):
        """Execute the full synchronous training loop."""
        print(f"╔══════════════════════════════════════════════════════╗")
        print(f"║          ProbZero Training — {self.config.board_size}×{self.config.board_size} Hex" +
              f"{' ' * (24 - len(str(self.config.board_size)) * 2)}║")
        print(f"╠══════════════════════════════════════════════════════╣")
        print(f"║  Device:     {self.device:<40s}║")
        print(f"║  Particles:  {self.config.num_particles:<40d}║")
        print(f"║  Batches:    {self.config.num_batches:<40d}║")
        print(f"║  Games/cycle:{self.config.games_per_cycle:<40d}║")
        print(f"║  Cycles:     {self.config.num_cycles:<40d}║")
        buf_str = f"on (max {self.config.replay_buffer_size:,})" if self.config.use_replay_buffer else "off (fresh data only)"
        print(f"║  Buffer:     {buf_str:<40s}║")
        print(f"╚══════════════════════════════════════════════════════╝")
        print()

        param_count = sum(p.numel() for p in self.model.parameters())
        print(f"Model parameters: {param_count:,}")
        print()

        for cycle in range(self.start_cycle, self.config.num_cycles + 1):
            cycle_start = time.time()

            # ── Self-Play Phase ──────────────────────────────────────────
            print(f"[Cycle {cycle}/{self.config.num_cycles}] Self-play...", end=" ", flush=True)

            cycle_samples: List[TrainingSample] = []

            if self.config.inference_games:
                games = shared_self_play(self.model, self.config, cycle)
            else:
                games = (self_play_trajectory(self.model, self.config)
                         for _ in range(self.config.games_per_cycle))
            for samples in games:
                cycle_samples.extend(samples)

            if self.config.use_replay_buffer:
                assert self.replay_buffer is not None
                self.replay_buffer.add_samples(cycle_samples)
                train_data = self.replay_buffer
            else:
                # No buffer: this dataset exists only for the current cycle.
                train_data = ReplayBuffer(capacity=len(cycle_samples) + 1)
                train_data.add_samples(cycle_samples)

            print(f"{len(cycle_samples)} samples from {self.config.games_per_cycle} games"
                  f"{f'  (buf={len(self.replay_buffer)})' if self.config.use_replay_buffer else '  (no buffer)'}")

            # ── Training Phase ───────────────────────────────────────────
            print(f"[Cycle {cycle}/{self.config.num_cycles}] Training...", end=" ", flush=True)

            losses = train_network(
                self.model, train_data,
                self.config, self.optimizer,
            )
            self.loss_history.append(losses)

            cycle_time = time.time() - cycle_start

            # ── Logging ──────────────────────────────────────────────────
            if cycle % self.config.log_interval == 0:
                print(
                    f"L_pol={losses['policy_loss']:.4f}  "
                    f"L_val={losses['value_loss']:.4f}  "
                    f"L_out={losses['outcome_loss']:.4f}  "
                    f"L_tot={losses['total_loss']:.4f}  "
                    f"buf={len(self.replay_buffer) if self.replay_buffer is not None else 0}  "
                    f"t={cycle_time:.1f}s"
                )

            # ── Checkpointing ────────────────────────────────────────────
            checkpoint = {
                'cycle': cycle,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'config': self.config,
                'loss_history': self.loss_history,
            }

            latest_path = os.path.join(
                self.config.checkpoint_dir, "model_latest.pt"
            )
            torch.save(checkpoint, latest_path)

            if cycle % self.checkpoint_every == 0 or cycle == self.config.num_cycles:
                ckpt_path = os.path.join(
                    self.config.checkpoint_dir, f"model_cycle_{cycle}.pt"
                )
                torch.save(checkpoint, ckpt_path)
                print(f"  → Checkpoint saved: {ckpt_path}")

        print("\n✓ Training complete!")
        return self.model
