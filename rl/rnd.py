"""Random Network Distillation on local tile observations."""

import torch
from torch import nn


def encoder(grid_shape):
    channels, height, width = grid_shape
    pooled = channels * ((height + 1) // 2) * ((width + 1) // 2)
    return nn.Sequential(nn.AvgPool2d(2, ceil_mode=True), nn.Flatten(),
                         nn.Linear(pooled, 64), nn.ReLU(), nn.Linear(64, 32))


class RND(nn.Module):
    def __init__(self, grid_shape, hidden, num_envs, gamma):
        super().__init__()
        self.target = encoder(grid_shape).requires_grad_(False)
        self.predictor = encoder(grid_shape)
        self.critic = nn.Linear(hidden, 1)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)
        self.gamma = gamma
        # Statistics stay on the CPU with the PPO rollout buffers.
        self.filtered = torch.zeros(num_envs, dtype=torch.float64)
        self.count, self.mean, self.m2 = 0, 0., 0.

    def errors(self, grid):
        grid = grid.float()
        return (self.predictor(grid) - self.target(grid)).square().mean(-1)

    def normalize(self, rewards):
        """Scale novelty by the running standard deviation of discounted sums."""
        filtered = torch.empty_like(rewards, dtype=torch.float64)
        for t, reward in enumerate(rewards):
            self.filtered.mul_(self.gamma).add_(reward)
            filtered[t] = self.filtered
        variance, mean = torch.var_mean(filtered, unbiased=False)
        count = filtered.numel()
        total = self.count + count
        delta = mean.item() - self.mean
        self.m2 += count * variance.item() + delta**2 * self.count * count / total
        self.mean += delta * count / total
        self.count = total
        return (rewards / max((self.m2 / total)**0.5, 1e-6)).clamp(max=5.)

    def normalization_state(self):
        return dict(filtered=self.filtered, count=self.count, mean=self.mean, m2=self.m2)

    def load_normalization_state(self, state):
        self.filtered.copy_(state['filtered'])
        self.count, self.mean, self.m2 = state['count'], state['mean'], state['m2']
