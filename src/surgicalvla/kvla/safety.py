from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

from surgicalvla.kvla.se3 import so3_exp


@dataclass
class SafetyLimits:
    max_step: float = 0.01
    workspace_lo: tuple[float, float, float] = (-1.0, -1.0, 0.0)
    workspace_hi: tuple[float, float, float] = (1.0, 1.0, 1.5)
    cone_axis: tuple[float, float, float] | None = None
    cone_half_angle: float = 3.1416
    tool_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    keep_out: list[tuple[tuple[float, float, float], float]] = field(default_factory=list)
    cbf_gamma: float = 0.5
    rcm: tuple[float, float, float] | None = None
    rcm_tolerance: float = 0.005


def clamp_step(p_prev: Tensor, p: Tensor, max_step: float) -> Tensor:
    d = p - p_prev
    n = d.norm(dim=-1, keepdim=True)
    return p_prev + d * (max_step / n.clamp_min(1e-9)).clamp(max=1.0)


def clamp_box(p: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
    return torch.maximum(torch.minimum(p, hi), lo)


def cbf_sphere(p_prev: Tensor, p: Tensor, centre: Tensor, radius: float, gamma: float) -> Tensor:
    h_prev = (p_prev - centre).norm(dim=-1, keepdim=True) - radius
    n = F.normalize(p_prev - centre, dim=-1, eps=1e-9)
    d = p - p_prev
    lower = -gamma * h_prev
    along = (d * n).sum(-1, keepdim=True)
    return p_prev + d + (lower - along).clamp_min(0) * n


def cone_project(r: Tensor, tool_axis: Tensor, cone_axis: Tensor, half_angle: float) -> Tensor:
    a = F.normalize(r @ tool_axis, dim=-1)
    c = F.normalize(cone_axis, dim=-1).expand_as(a)
    ang = torch.acos((a * c).sum(-1).clamp(-1, 1))
    excess = (ang - half_angle).clamp_min(0)
    axis = F.normalize(torch.cross(a, c, dim=-1), dim=-1, eps=1e-9)
    return so3_exp(axis * excess[..., None]) @ r


def rcm_distance(p: Tensor, r: Tensor, tool_axis: Tensor, rcm: Tensor) -> Tensor:
    a = F.normalize(r @ tool_axis, dim=-1)
    v = rcm - p
    return (v - (v * a).sum(-1, keepdim=True) * a).norm(dim=-1)


def filter_chunk(p0: Tensor, p: Tensor, r: Tensor, limits: SafetyLimits) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    lo = torch.tensor(limits.workspace_lo, device=p.device, dtype=p.dtype)
    hi = torch.tensor(limits.workspace_hi, device=p.device, dtype=p.dtype)
    tool = torch.tensor(limits.tool_axis, device=p.device, dtype=p.dtype)
    out_p, out_r, prev = [], [], p0
    edits = torch.zeros(p.shape[:2], device=p.device)
    for k in range(p.shape[1]):
        q = clamp_step(prev, p[:, k], limits.max_step)
        for centre, radius in limits.keep_out:
            q = cbf_sphere(prev, q, torch.tensor(centre, device=p.device, dtype=p.dtype), radius, limits.cbf_gamma)
        q = clamp_box(q, lo, hi)
        rk = r[:, k]
        if limits.cone_axis is not None:
            rk = cone_project(rk, tool, torch.tensor(limits.cone_axis, device=p.device, dtype=p.dtype), limits.cone_half_angle)
        edits[:, k] = (q - p[:, k]).norm(dim=-1)
        out_p.append(q)
        out_r.append(rk)
        prev = q
    p_out, r_out = torch.stack(out_p, 1), torch.stack(out_r, 1)
    info = {"position_edit": edits}
    if limits.rcm is not None:
        rcm = torch.tensor(limits.rcm, device=p.device, dtype=p.dtype)
        info["rcm_violation"] = rcm_distance(p_out, r_out, tool, rcm) > limits.rcm_tolerance
    return p_out, r_out, info


class GripperTrigger:
    def __init__(self, close_above: float = 0.6, open_below: float = 0.4, min_dwell: int = 5):
        self.close_above, self.open_below, self.min_dwell = close_above, open_below, min_dwell
        self.state: Tensor | None = None
        self.age: Tensor | None = None

    def reset(self, closed: Tensor) -> None:
        self.state = closed.bool().clone()
        self.age = torch.full_like(closed, self.min_dwell, dtype=torch.long)

    def __call__(self, command: Tensor, release_allowed: Tensor | None = None) -> Tensor:
        if self.state is None:
            self.reset(command > 0.5)
        want_close = command > self.close_above
        want_open = command < self.open_below
        if release_allowed is not None:
            want_open = want_open & release_allowed.bool()
        settled = self.age >= self.min_dwell
        flip = settled & ((~self.state & want_close) | (self.state & want_open))
        self.state = self.state ^ flip
        self.age = torch.where(flip, torch.ones_like(self.age), self.age + 1)
        return self.state.float()


MODES = ("reach", "grasp", "transport", "align", "release", "hold")
EXECUTE_STEPS = {"reach": 20, "grasp": 5, "transport": 20, "align": 5, "release": 5, "hold": 10}


def execute_steps(mode_probs: Tensor, previous: Tensor | None = None, margin: float = 0.2) -> tuple[Tensor, Tensor]:
    mode = mode_probs.argmax(-1)
    if previous is not None:
        keep = mode_probs.gather(-1, previous[:, None])[:, 0] + margin >= mode_probs.max(-1).values
        mode = torch.where(keep, previous, mode)
    steps = torch.tensor([EXECUTE_STEPS[m] for m in MODES], device=mode.device)[mode]
    return mode, steps


__all__ = ["EXECUTE_STEPS", "GripperTrigger", "MODES", "SafetyLimits", "cbf_sphere", "clamp_box", "clamp_step",
           "cone_project", "execute_steps", "filter_chunk", "rcm_distance"]
