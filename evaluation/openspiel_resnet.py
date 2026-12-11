"""PyTorch execution of OpenSpiel 2.0.2's Linen Hex ResNet for ProbZero.

The AlphaZero arm uses the upstream Flax model and learner directly.
"""

import numpy as np
import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, outputs, kernel, activate=True):
        super().__init__(
            nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2),
            nn.BatchNorm2d(outputs, eps=1e-5, momentum=0.01),
            nn.ReLU() if activate else nn.Identity(),
        )

    def load_linen(self, params, stats):
        conv, norm, _ = self
        load_affine(conv, params["Conv_0"], (3, 2, 0, 1))
        load_tensor(norm.weight, params["BatchNorm_0"]["scale"])
        load_tensor(norm.bias, params["BatchNorm_0"]["bias"])
        load_tensor(norm.running_mean, stats["BatchNorm_0"]["mean"])
        load_tensor(norm.running_var, stats["BatchNorm_0"]["var"])


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = ConvBlock(width, width, 3)
        self.second = ConvBlock(width, width, 3, activate=False)

    def forward(self, inputs):
        return (inputs + self.second(self.first(inputs))).relu()


class Head(nn.Module):
    def __init__(self, width, height, spatial_width, planes, outputs):
        super().__init__()
        self.conv = ConvBlock(width, planes, 1)
        self.hidden = nn.Linear(height * spatial_width * planes, width)
        self.output = nn.Linear(width, outputs)

    def forward(self, inputs):
        flat = self.conv(inputs).permute(0, 2, 3, 1).flatten(1)
        return self.output(self.hidden(flat).relu())

    def load_linen(self, params, stats):
        self.conv.load_linen(params["ConvBlock_0"], stats["ConvBlock_0"])
        load_affine(self.hidden, params["MLPBlock_0"]["Dense_0"], (1, 0))
        load_affine(self.output, params["MLPBlock_1"]["Dense_0"], (1, 0))


def load_tensor(target, source):
    target.copy_(torch.tensor(np.asarray(source), dtype=target.dtype))


def load_affine(module, params, permutation):
    load_tensor(module.weight, np.asarray(params["kernel"]).transpose(permutation))
    load_tensor(module.bias, params["bias"])


def hex_observation_nhwc(observation, board_size):
    """Convert OpenSpiel's flat CHW observation to the Linen HWC grid."""
    planes = np.asarray(observation, dtype=np.float32).reshape(3, board_size, board_size)
    return np.ascontiguousarray(planes.transpose(1, 2, 0))


class OpenSpielHexResNet(nn.Module):
    def __init__(self, shape, board_size, width, depth, outcome=True):
        super().__init__()
        self.shape = tuple(shape)
        self.board_size = board_size
        height, spatial_width, channels = self.shape
        self.stem = ConvBlock(channels, width, 3)
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(depth)))
        self.policy = Head(width, height, spatial_width, 2, board_size**2)
        self.value = Head(width, height, spatial_width, 1, 1)
        self.outcome = Head(width, height, spatial_width, 1, 1) if outcome else None

    def observation(self, current_player_planes):
        # Reconstruct OpenSpiel stone planes, then use channels-last spatial layout.
        current, other = current_player_planes.unbind(1)
        player_zero_turn = (current + other).sum(dim=(1, 2)).remainder(2) == 0
        x = torch.where(player_zero_turn[:, None, None], current, other)
        o = current + other - x
        return torch.stack((x, o, 1 - x - o), dim=-1)

    def predict_observations(self, observations):
        x = observations.reshape(-1, *self.shape).permute(0, 3, 1, 2)
        features = self.blocks(self.stem(x))
        outcome = self.outcome(features) if self.outcome is not None else None
        return self.policy(features), self.value(features), outcome

    def forward(self, current_player_planes):
        return self.predict_observations(self.observation(current_player_planes))

    @torch.no_grad()
    def load_linen(self, state):
        params, stats = state.params, state.batch_stats
        self.stem.load_linen(params["ConvBlock_0"], stats["ConvBlock_0"])
        for i, block in enumerate(self.blocks):
            residual = f"ResidualBlock_{i}"
            for j, layer in enumerate((block.first, block.second)):
                name = f"ConvBlock_{j}"
                layer.load_linen(params[residual][name], stats[residual][name])
        self.policy.load_linen(params["PolicyHead_0"], stats["PolicyHead_0"])
        self.value.load_linen(params["ValueHead_0"], stats["ValueHead_0"])


class NativeLearner:
    """Count cache misses and JIT the upstream inference mapping."""

    def __init__(self, model, board_size):
        import jax
        import jax.numpy as jnp

        self.model = model
        self.board_size = board_size
        self.positions = 0
        apply = model._state.apply_fn

        @jax.jit
        def predict(params, batch_stats, observation, legal):
            logits, value = apply(
                {"params": params, "batch_stats": batch_stats},
                observation, training=False, mutable=False,
            )
            logits = jnp.where(legal, logits, jnp.finfo(jnp.float32).min)
            return value, jax.nn.softmax(logits)

        self.predict = predict

    def inference(self, observation, legal):
        state = self.model._state
        value, policy = self.predict(
            state.params, state.batch_stats,
            hex_observation_nhwc(observation, self.board_size), np.asarray(legal, dtype=bool),
        )
        self.positions += 1
        return np.asarray(value), np.asarray(policy)
