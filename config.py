"""
Centralized configuration for ProbZero Hex.

All hyperparameters in one place, organized by category.
"""

from dataclasses import dataclass, field


@dataclass
class Config:
    """Complete configuration for ProbZero training on Hex."""

    # ── Game ──────────────────────────────────────────────────────────────
    board_size: int = 5  # N for NxN Hex board

    # ── Network Architecture ─────────────────────────────────────────────
    num_channels: int = 64       # C: channels in residual body
    num_res_blocks: int = 4      # K: number of residual blocks
    head_channels: int = 32      # Intermediate channels in policy/value/outcome heads

    # ── Search ───────────────────────────────────────────────────────────
    num_particles: int = 64      # V: particles per simulation batch
    num_batches: int = 8         # B: simulation batches per move
    temperature: float = 1.0     # τ: temperature for softmax over search values
    terminal_logit: float = 10.0 # Hardcoded logit magnitude for terminal states

    # ── Training ─────────────────────────────────────────────────────────
    learning_rate: float = 1e-3        # η: optimizer learning rate
    weight_decay: float = 1e-4         # L2 regularization
    batch_size: int = 256              # Minibatch size for training
    num_cycles: int = 50               # Total training cycles
    games_per_cycle: int = 20          # Self-play games per cycle
    epochs_per_cycle: int = 1          # Training epochs per cycle
    use_replay_buffer: bool = True     # If False, train only on current cycle's data
    replay_buffer_size: int = 100_000  # Max stored samples (only used if use_replay_buffer=True)
    min_visit_threshold: int = 1       # Min visits to include node in dataset

    # ── System ───────────────────────────────────────────────────────────
    device: str = "auto"         # "auto", "cuda", or "cpu"
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 1        # Print stats every N cycles
    num_workers: int = 1

    @property
    def action_size(self) -> int:
        """Total number of possible actions (one per cell)."""
        return self.board_size * self.board_size

    def resolve_device(self) -> str:
        """Resolve 'auto' device to cuda or cpu."""
        if self.device == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device
