from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from surgicalvla.kvla.flow import NEGATIVE, NULL, POSITIVE


def sparse_rewards(length: int, success: bool, fail_cost: float) -> Tensor:
    r = -torch.ones(length)
    r[-1] = 0.0 if success else -fail_cost
    return r


def returns_to_go(rewards: Tensor) -> Tensor:
    return rewards.flip(-1).cumsum(-1).flip(-1)


def normalise_returns(returns: Tensor, max_length: int, fail_cost: float) -> Tensor:
    return (returns / (max_length + fail_cost)).clamp(-1, 0)


def support(n_bins: int, device=None) -> Tensor:
    return torch.linspace(-1, 0, n_bins, device=device)


def two_hot(values: Tensor, n_bins: int) -> Tensor:
    x = (values.clamp(-1, 0) + 1) * (n_bins - 1)
    lo = x.floor().long().clamp(0, n_bins - 1)
    hi = (lo + 1).clamp(max=n_bins - 1)
    w_hi = x - lo.float()
    out = torch.zeros(*values.shape, n_bins, device=values.device)
    out.scatter_add_(-1, lo[..., None], (1 - w_hi)[..., None])
    out.scatter_add_(-1, hi[..., None], w_hi[..., None])
    return out


class DistributionalValueHead(nn.Module):
    def __init__(self, d_in: int, n_bins: int = 201, hidden: int = 512):
        super().__init__()
        self.n_bins = n_bins
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, n_bins))

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features)

    def expectation(self, logits: Tensor) -> Tensor:
        return logits.softmax(-1) @ support(self.n_bins, logits.device)

    def loss(self, logits: Tensor, target: Tensor) -> Tensor:
        return -(two_hot(target, self.n_bins) * F.log_softmax(logits, -1)).sum(-1).mean()


def nstep_advantage(rewards: Tensor, values: Tensor, n: int) -> Tensor:
    t = rewards.shape[-1]
    padded_v = torch.cat([values, torch.zeros_like(values[..., :1])], -1)
    csum = torch.cat([torch.zeros_like(rewards[..., :1]), rewards.cumsum(-1)], -1)
    idx = torch.arange(t, device=rewards.device)
    end = (idx + n).clamp(max=t)
    return csum[..., end] - csum[..., idx] + padded_v[..., end] - values


def mc_advantage(rewards: Tensor, values: Tensor) -> Tensor:
    return returns_to_go(rewards) - values


def task_thresholds(advantages: Tensor, task_ids: Tensor, top_fraction: float) -> dict[int, float]:
    return {int(k): float(torch.quantile(advantages[task_ids == k].float(), 1 - top_fraction)) for k in task_ids.unique()}


def improvement_indicator(advantages: Tensor, thresholds: Tensor, intervention: Tensor | None = None,
                          drop_prob: float = 0.0, generator: torch.Generator | None = None) -> Tensor:
    ind = torch.where(advantages > thresholds, POSITIVE, NEGATIVE)
    if intervention is not None:
        ind = torch.where(intervention.bool(), torch.full_like(ind, POSITIVE), ind)
    if drop_prob > 0:
        drop = torch.rand(ind.shape, generator=generator, device=ind.device) < drop_prob
        ind = torch.where(drop, torch.full_like(ind, NULL), ind)
    return ind


__all__ = ["DistributionalValueHead", "improvement_indicator", "mc_advantage", "normalise_returns", "nstep_advantage",
           "returns_to_go", "sparse_rewards", "support", "task_thresholds", "two_hot"]
