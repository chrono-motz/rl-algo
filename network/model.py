"""
ProbZero Neural Network Architecture.

ResNet with three decoupled output heads:
- Policy head:  raw action logits (no softmax)
- Value head:   single scalar logit (no tanh)
- Outcome head: single scalar logit (no tanh)

No activation functions at the output layer — mapping to probability space
is handled dynamically during search and loss computation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ResidualBlock(nn.Module):
    """
    Standard residual block: Conv3x3 → BN → ReLU → Conv3x3 → BN + skip → ReLU.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class ProbZeroNet(nn.Module):
    """
    Neural network f_θ for ProbZero.

    Input:  X ∈ ℝ^(batch, 2, N, N) — two binary planes (current player, opponent)
    Output: (policy_logits, value_logit, outcome_logit)
        - policy_logits: ℝ^(batch, N*N) — raw action logits
        - value_logit:   ℝ^(batch, 1)   — heuristic search value logit
        - outcome_logit: ℝ^(batch, 1)   — grounded terminal outcome logit
    """

    def __init__(self, board_size: int, num_channels: int = 64,
                 num_res_blocks: int = 4, head_channels: int = 32):
        super().__init__()

        self.board_size = board_size
        self.action_size = board_size * board_size
        self.num_channels = num_channels

        # ── Shared Representation ────────────────────────────────────────
        # Convolutional stem
        self.stem = nn.Sequential(
            nn.Conv2d(2, num_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(inplace=True),
        )

        # Residual body
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(num_channels) for _ in range(num_res_blocks)]
        )

        # ── Policy Head ──────────────────────────────────────────────────
        self.policy_conv = nn.Sequential(
            nn.Conv2d(num_channels, head_channels, 1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(head_channels * board_size * board_size,
                                   self.action_size)

        # ── Value Head ───────────────────────────────────────────────────
        self.value_conv = nn.Sequential(
            nn.Conv2d(num_channels, head_channels, 1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        self.value_fc1 = nn.Linear(head_channels * board_size * board_size,
                                   num_channels)
        self.value_fc2 = nn.Linear(num_channels, 1)

        # ── Outcome Head (independently parameterized) ───────────────────
        self.outcome_conv = nn.Sequential(
            nn.Conv2d(num_channels, head_channels, 1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        self.outcome_fc1 = nn.Linear(head_channels * board_size * board_size,
                                     num_channels)
        self.outcome_fc2 = nn.Linear(num_channels, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, 2, N, N)

        Returns:
            (policy_logits, value_logit, outcome_logit):
                - policy_logits: (batch, N*N) raw logits, NO softmax
                - value_logit:   (batch, 1)   raw logit,  NO tanh
                - outcome_logit: (batch, 1)   raw logit,  NO tanh
        """
        batch_size = x.shape[0]

        # Shared backbone
        shared = self.res_blocks(self.stem(x))

        # Policy head → raw logits
        p = self.policy_conv(shared)
        p = p.view(batch_size, -1)
        p = self.policy_fc(p)  # (batch, action_size)

        # Value head → scalar logit
        v = self.value_conv(shared)
        v = v.view(batch_size, -1)
        v = F.relu(self.value_fc1(v))
        v = self.value_fc2(v)  # (batch, 1)

        # Outcome head → scalar logit
        z = self.outcome_conv(shared)
        z = z.view(batch_size, -1)
        z = F.relu(self.outcome_fc1(z))
        z = self.outcome_fc2(z)  # (batch, 1)

        return p, v, z
