"""Shared-network adapter for OpenSpiel's AlphaZero evaluator and learner."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


def encode_open_spiel_hex(observation, board_size, *, transpose=False):
    """Convert one no-swap OpenSpiel Hex position to ProbZero's two planes."""
    planes = np.asarray(observation, dtype=np.float32).reshape(3, board_size, board_size)
    # The OpenSpiel implementation uses player 0, player 1, then empty.
    stones = planes[:2]
    if int(stones.sum()) % 2:
        stones = stones[::-1]
    if transpose:
        stones = stones.transpose(0, 2, 1)
    return stones.copy(order="C")


@dataclass(frozen=True)
class AlphaZeroLosses:
    policy: float
    value: float
    l2: float


class SharedAlphaZeroModel:
    """Use the same PyTorch predictor while retaining AlphaZero targets and loss."""

    def __init__(self, model, learning_rate, weight_decay, *, transpose=False):
        self.model = model
        self.weight_decay = weight_decay
        self.transpose = transpose
        self.positions = 0
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        # OpenSpiel NNX applies coupled L2 to kernels. Its AlphaZero
        # objective has no outcome term, so that head gets no L2 either.
        self.regularized = [
            parameter for name, parameter in model.named_parameters()
            if not name.startswith("outcome_") and parameter.ndim > 1
        ]

    def predict(self, observation):
        encoding = encode_open_spiel_hex(
            observation, self.model.board_size, transpose=self.transpose,
        )
        logits, value, _ = self.model(torch.from_numpy(encoding).unsqueeze(0))
        if self.transpose:
            size = self.model.board_size
            logits = logits.reshape(1, size, size).transpose(1, 2).flatten(1)
        return logits.squeeze(0), value.tanh().reshape(())

    @torch.no_grad()
    def inference(self, observation, legals_mask):
        self.model.eval()
        logits, value = self.predict(observation)
        mask = torch.tensor(np.asarray(legals_mask), dtype=torch.bool).reshape_as(logits)
        self.positions += 1
        return value.numpy(), logits.masked_fill(~mask, -torch.inf).softmax(0).numpy()

    def update(self, sample):
        return self.update_batch([sample])

    def update_batch(self, samples):
        self.model.train()
        size = self.model.board_size
        encodings = np.stack([
            encode_open_spiel_hex(sample.observation, size, transpose=self.transpose)
            for sample in samples
        ])
        logits, value, _ = self.model(torch.from_numpy(encodings))
        if self.transpose:
            logits = logits.reshape(-1, size, size).transpose(1, 2).flatten(1)
        mask = torch.tensor(np.asarray([sample.legals_mask for sample in samples]), dtype=torch.bool)
        target_policy = torch.tensor(np.asarray([sample.policy for sample in samples]), dtype=torch.float32)
        target_value = torch.tensor(np.asarray([sample.value for sample in samples]), dtype=torch.float32)
        log_policy = F.log_softmax(logits.masked_fill(~mask, -torch.inf), dim=-1)
        policy_loss = -(target_policy * log_policy.masked_fill(~mask, 0)).sum(dim=1).mean()
        value_loss = 0.5 * (value.tanh().flatten() - target_value.flatten()).square().mean()
        l2_loss = self.weight_decay * sum(p.square().sum() for p in self.regularized)
        self.optimizer.zero_grad(set_to_none=True)
        (policy_loss + value_loss + l2_loss).backward()
        self.optimizer.step()
        return AlphaZeroLosses(policy_loss.item(), value_loss.item(), l2_loss.item())
