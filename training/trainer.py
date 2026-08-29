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

from config import Config
from network.model import ProbZeroNet
from training.self_play import TrainingSample, self_play_worker
from probzero.search import run_inference

import multiprocessing as mp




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
        return (
            torch.tensor(sample.state_encoding, dtype=torch.float32),
            torch.tensor(sample.search_policy, dtype=torch.float32),
            torch.tensor(sample.value_logit, dtype=torch.float32),
            torch.tensor(sample.outcome_logit, dtype=torch.float32),
            torch.tensor(sample.weight, dtype=torch.float32),
            torch.tensor(sample.legal_mask, dtype=torch.float32),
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
            # Mask illegal moves to -inf
            illegal_mask = (masks < 0.5)  # True where illegal
            masked_logits = pred_policy.clone()
            masked_logits[illegal_mask] = float('-inf')

            # Cross-entropy: -Σ π(a) · log(softmax(p̂_a))
            log_probs = F.log_softmax(masked_logits, dim=-1)
            # Use nan_to_num to handle 0 * -inf = NaN at illegal positions
            L_policy = -(target_policies * log_probs).nan_to_num(0.0).sum(dim=-1)  # (batch,)

            # Weighted policy loss
            policy_loss = (w_hat * L_policy).sum() / batch_size

            # ── Value Loss: Binary Cross-Entropy ─────────────────────────
            # Map targets to probability space, use logits-based BCE for
            # numerical stability (handles extreme logit values gracefully)
            p_v = torch.sigmoid(target_values)

            # F.binary_cross_entropy_with_logits is stable: it uses
            # log-sum-exp internally instead of log(sigmoid(x))
            L_value = F.binary_cross_entropy_with_logits(
                pred_value, p_v, reduction='none'
            )  # (batch,)

            value_loss = (w_hat * L_value).sum() / batch_size

            # ── Outcome Loss: BCE (only terminal-path samples) ───────────
            p_z = torch.sigmoid(target_outcomes)

            L_outcome = F.binary_cross_entropy_with_logits(
                pred_outcome, p_z, reduction='none'
            )  # (batch,)

            # Apply only to terminal-path samples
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
        self.replay_buffer = ReplayBuffer(config.replay_buffer_size)

        # Checkpoint directory
        os.makedirs(config.checkpoint_dir, exist_ok=True)

        # Metrics history
        self.loss_history: List[dict] = []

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

        for cycle in range(1, self.config.num_cycles + 1):
            cycle_start = time.time()

            # ── Self-Play Phase ──────────────────────────────────────────
            print(
                f"[Cycle {cycle}/{self.config.num_cycles}] "
                f"Self-play...",
                end=" ",
                flush=True,
            )

            cycle_samples = self._run_parallel_self_play()

            if self.config.use_replay_buffer:
                self.replay_buffer.add_samples(cycle_samples)
                train_data = self.replay_buffer
            else:
                # No buffer: train only on this cycle's fresh data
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
                    f"buf={len(self.replay_buffer)}  "
                    f"t={cycle_time:.1f}s"
                )

            # ── Checkpointing ────────────────────────────────────────────
            if cycle % 10 == 0 or cycle == self.config.num_cycles:
                ckpt_path = os.path.join(
                    self.config.checkpoint_dir, f"model_cycle_{cycle}.pt"
                )
                torch.save({
                    'cycle': cycle,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'config': self.config,
                    'loss_history': self.loss_history,
                }, ckpt_path)
                print(f"  → Checkpoint saved: {ckpt_path}")

        print("\n✓ Training complete!")
        return self.model

    def _run_parallel_self_play(self) -> List[TrainingSample]:
        """
        Run self-play games in synchronous waves.

        - At most num_workers games run simultaneously.
        - A worker owns exactly one game.
        - When a game finishes, that worker does NOT start another game.
        - The next wave starts only after every game in the current
        wave has finished.
        - Neural-network inference remains in the main process/GPU.
        """

        ctx = mp.get_context("spawn")

        num_workers = min(
            self.config.num_workers,
            self.config.games_per_cycle,
        )

        print(f"  Using {num_workers} self-play workers")

        all_samples: List[TrainingSample] = []
        games_completed = 0

        while games_completed < self.config.games_per_cycle:

            # Number of games to run in THIS wave.
            wave_size = min(
                num_workers,
                self.config.games_per_cycle - games_completed,
            )

            print(
                f"  Starting wave: {wave_size} games "
                f"({games_completed + 1}-"
                f"{games_completed + wave_size})"
            )

            # ---------------------------------------------------------
            # One request queue + one result queue per worker.
            # ---------------------------------------------------------

            request_queues = [
                ctx.Queue()
                for _ in range(wave_size)
            ]

            result_queues = [
                ctx.Queue()
                for _ in range(wave_size)
            ]

            # ---------------------------------------------------------
            # Start exactly wave_size workers.
            # ---------------------------------------------------------

            workers = []

            for worker_id in range(wave_size):

                p = ctx.Process(
                    target=self_play_worker,
                    args=(
                        request_queues[worker_id],
                        result_queues[worker_id],
                        self.config,
                    ),
                )

                p.start()
                workers.append(p)

            # Every worker in this wave is initially active.
            active_workers = set(range(wave_size))

            try:

                # =====================================================
                # Run this wave until EVERY game is finished.
                # =====================================================

                while active_workers:

                    # -------------------------------------------------
                    # Collect exactly one message from every ACTIVE
                    # worker.
                    #
                    # This is the synchronization barrier.
                    # -------------------------------------------------

                    messages = {}

                    for worker_id in list(active_workers):
                        messages[worker_id] = request_queues[worker_id].get()

                    # -------------------------------------------------
                    # Process the messages.
                    # -------------------------------------------------

                    inference_requests = []
                    next_active_workers = set(active_workers)

                    for worker_id, message in messages.items():

                        message_type, payload = message

                        if message_type == "INFER":

                            inference_requests.append(
                                (worker_id, payload)
                            )

                        elif message_type == "DONE":

                            # This game is permanently finished.
                            all_samples.extend(payload)

                            next_active_workers.remove(worker_id)

                        elif message_type == "ERROR":
                            raise RuntimeError(
                                f"Self-play worker {worker_id} failed:\n{payload}"
                            )   

                    # -------------------------------------------------
                    # Combine all inference requests from this round.
                    # -------------------------------------------------

                    worker_batches = []

                    slices = {}
                    cursor = 0

                    for worker_id, batch_array in inference_requests:

                        if batch_array is None:
                            slices[worker_id] = (cursor, cursor)
                            continue

                        start = cursor

                        worker_batches.append(batch_array)

                        cursor += batch_array.shape[0]

                        end = cursor

                        slices[worker_id] = (start, end)

                    if worker_batches:
                        combined_batch = np.concatenate(
                            worker_batches,
                            axis=0,
                        )
                    else:
                        combined_batch = None

                    # -------------------------------------------------
                    # ONE GPU forward pass for the whole wave/round.
                    # -------------------------------------------------

                    if combined_batch is not None:

                        (
                            policy_logits,
                            value_logits,
                            outcome_logits,
                        ) = run_inference(
                            model=self.model,
                            batch_array=combined_batch,
                            device=self.device,
                        )

                    # -------------------------------------------------
                    # Scatter predictions back to each worker.
                    # -------------------------------------------------

                    for worker_id, batch_array in inference_requests:

                        start, end = slices[worker_id]

                        if start == end:
                            result_queues[worker_id].put(None)
                            continue

                        worker_predictions = (
                            policy_logits[start:end],
                            value_logits[start:end],
                            outcome_logits[start:end],
                        )

                        result_queues[worker_id].put(
                            worker_predictions
                        )

                    # -------------------------------------------------
                    # Only workers whose games are still alive
                    # participate in the next simulation round.
                    # -------------------------------------------------

                    active_workers = next_active_workers

                # At this point EVERY game in this wave is DONE.

            finally:
                for p in workers:
                    if p.is_alive():
                        p.terminate()

                # Wait for all workers in this wave to terminate.
                for p in workers:
                    p.join()

                # Clean up queues.
                for q in request_queues:
                    q.close()

                for q in result_queues:
                    q.close()

            # This entire wave is now complete.
            games_completed += wave_size

            print(
                f"  Wave complete: "
                f"{games_completed}/{self.config.games_per_cycle} games"
            )

        return all_samples