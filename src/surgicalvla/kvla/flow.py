from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

NULL, NEGATIVE, POSITIVE = 0, 1, 2


def sample_eta(batch: int, device) -> Tensor:
    beta = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0)).sample((batch,)).to(device)
    return 1 - (0.999 * beta + 0.001)


def interpolate(action: Tensor, source: Tensor, eta: Tensor) -> Tensor:
    e = eta[:, None, None]
    return e * action + (1 - e) * source


def flow_loss(velocity: Tensor, action: Tensor, source: Tensor, eta: Tensor, valid: Tensor | None = None) -> Tensor:
    err = (velocity - (action - source)).pow(2).mean(-1)
    w = torch.exp(-eta / 2)[:, None]
    if valid is None:
        return (err * w).mean()
    v = valid.to(err.dtype)
    return (err * w * v).sum() / v.sum().clamp_min(1)


def guided(velocity_fn: Callable[[Tensor, Tensor, Tensor], Tensor], x: Tensor, eta: Tensor, indicator: Tensor,
           beta: float) -> Tensor:
    cond = velocity_fn(x, eta, indicator)
    if beta == 1.0:
        return cond
    uncond = velocity_fn(x, eta, torch.full_like(indicator, NULL))
    return uncond + beta * (cond - uncond)


def euler_sample(velocity_fn: Callable[[Tensor, Tensor, Tensor], Tensor], source: Tensor, steps: int, indicator: Tensor,
                 beta: float = 1.0) -> Tensor:
    x = source
    for i in range(steps):
        eta = torch.full((x.shape[0],), i / steps, device=x.device, dtype=x.dtype)
        x = x + guided(velocity_fn, x, eta, indicator, beta) / steps
    return x


__all__ = ["NEGATIVE", "NULL", "POSITIVE", "euler_sample", "flow_loss", "guided", "interpolate", "sample_eta"]
