from __future__ import annotations

import torch
from torch import Tensor

from surgicalvla.kvla.se3 import relative_chunk, so3_exp, so3_log


def min_jerk(s: Tensor) -> Tensor:
    s = s.clamp(0, 1)
    return s**3 * (10 - 15 * s + 6 * s**2)


def phase(batch: int, horizon: int, reach_steps: Tensor | None, device, dtype) -> Tensor:
    k = torch.arange(1, horizon + 1, device=device, dtype=dtype)[None].expand(batch, -1)
    n = torch.full((batch, 1), float(horizon), device=device, dtype=dtype) if reach_steps is None else reach_steps.to(dtype)[:, None]
    return min_jerk(k / n.clamp_min(1))


def kinematic_path(p0: Tensor, r0: Tensor, p_goal: Tensor, r_goal: Tensor, horizon: int,
                   reach_steps: Tensor | None = None) -> tuple[Tensor, Tensor]:
    s = phase(p0.shape[0], horizon, reach_steps, p0.device, p0.dtype)
    p = p0[:, None] + s[..., None] * (p_goal - p0)[:, None]
    w = so3_log(r0.transpose(-1, -2) @ r_goal)
    r = r0[:, None] @ so3_exp(s[..., None] * w[:, None])
    return p, r


def limit_steps(dp: Tensor, max_step: float | None) -> Tensor:
    if max_step is None:
        return dp
    n = dp.norm(dim=-1, keepdim=True)
    return dp * (max_step / n.clamp_min(1e-9)).clamp(max=1.0)


def kinematic_prior(p0: Tensor, r0: Tensor, p_goal: Tensor, r_goal: Tensor, horizon: int, grip: Tensor | None = None,
                    reach_steps: Tensor | None = None, max_step: float | None = None, pos_unit: float = 1.0,
                    world: bool = False) -> Tensor:
    p, r = kinematic_path(p0, r0, p_goal, r_goal, horizon, reach_steps)
    dp, dr = relative_chunk(p0, r0, p, r, world)
    parts = [limit_steps(dp, max_step) / pos_unit, dr]
    if grip is not None:
        parts.append(grip[:, None, None].expand(-1, horizon, 1).to(dp.dtype))
    return torch.cat(parts, -1)


def prior_confidence(log_sigma_pos: Tensor, tolerance: float) -> Tensor:
    return torch.exp(-log_sigma_pos.exp().mean(-1) / tolerance)


def source_sample(mean: Tensor, confidence: Tensor, noise: Tensor, min_scale: float) -> Tensor:
    lam = confidence.clamp(0, 1)[:, None, None]
    return lam * mean + (1 - lam * (1 - min_scale)) * noise


__all__ = ["kinematic_path", "kinematic_prior", "limit_steps", "min_jerk", "phase", "prior_confidence", "source_sample"]
