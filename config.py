"""
Centralized configuration for ProbZero Hex.

All hyperparameters in one place, organized by category.
"""

from dataclasses import dataclass


@dataclass
class Config:
    """Complete configuration for ProbZero training on Hex."""

    # ── Game ──────────────────────────────────────────────────────────────
    board_size: int = 5

    # ── Network Architecture ─────────────────────────────────────────────
    num_channels: int = 64
    num_res_blocks: int = 8
    head_channels: int = 32

    # ── Search ───────────────────────────────────────────────────────────
    num_particles: int = 64
    num_batches: int = 8
    temperature: float = 1.0
    terminal_logit: float = 10.0

    # ── Training ─────────────────────────────────────────────────────────
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    num_cycles: int = 50
    games_per_cycle: int = 20
    epochs_per_cycle: int = 1
    use_replay_buffer: bool = True
    replay_buffer_size: int = 100_000
    min_visit_threshold: int = 1

    # ── System ───────────────────────────────────────────────────────────
    device: str = "auto"
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 1

    # ── Parallel Self-Play ──────────────────────────────────────────────
    multi_worker: bool = False
    num_workers: int = 16
    gpu_id: int = 0

    # ── Checkpoint / Dataset Management ─────────────────────────────────
    checkpoint_every: int = 10
    store_cycle_data: bool = False
    cycle_data_dir: str = "cycle_data"
    worker_log_dir: str = "worker_logs"
    resume: bool = False

    # ── Reproducibility ─────────────────────────────────────────────────
    seed: int = 12345

    # Match total visit weight across full training batches when enabled.
    balance_batch_weights: bool = False
    outcome_value_bootstrap: bool = False
    normalize_outcome_weights: bool = False
    explored_policy_targets: bool = False
    binary_hex_targets: bool = False
    sqrt_visits: bool = False
    visit_power: float = 1.0
    double_bce: bool = False
    refresh_graph: bool = False
    expansion_mix: float = 0.0

    @property
    def action_size(self) -> int:
        return self.board_size * self.board_size

    def resolve_device(self) -> str:
        if self.device == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device
