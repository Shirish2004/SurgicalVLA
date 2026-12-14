from __future__ import annotations

import torch
from torch import Tensor

from surgicalvla.kvla.safety import MODES
from surgicalvla.kvla.se3 import matrix_to_rot6d


def gripper_events(grip: Tensor, threshold: float = 0.5) -> Tensor:
    closed = grip > threshold
    ev = torch.zeros_like(closed)
    ev[1:] = closed[1:] != closed[:-1]
    return ev


def self_targets(pos: Tensor, rot: Tensor, grip: Tensor, horizon: int) -> tuple[Tensor, Tensor, Tensor]:
    t = pos.shape[0]
    ev = gripper_events(grip)
    nxt = torch.full((t,), t - 1, dtype=torch.long)
    last = t - 1
    for i in range(t - 1, -1, -1):
        nxt[i] = last
        if ev[i]:
            last = i
    idx = torch.minimum(nxt, (torch.arange(t) + horizon).clamp(max=t - 1))
    return pos[idx], matrix_to_rot6d(rot[idx]), idx


def self_modes(pos: Tensor, grip: Tensor, speed_eps: float = 2e-4, window: int = 5, threshold: float = 0.5) -> Tensor:
    t = pos.shape[0]
    closed = grip > threshold
    speed = torch.zeros(t)
    speed[1:] = (pos[1:] - pos[:-1]).norm(dim=-1)
    ev = gripper_events(grip, threshold)
    near_event = torch.zeros(t, dtype=torch.bool)
    for i in torch.nonzero(ev).flatten().tolist():
        near_event[max(0, i - window): i + window] = True
    m = torch.full((t,), MODES.index("reach"), dtype=torch.long)
    m[closed] = MODES.index("transport")
    m[closed & (speed < speed_eps)] = MODES.index("hold")
    slow = speed < 4 * speed_eps
    m[~closed & slow & ~near_event] = MODES.index("align")
    for i in torch.nonzero(ev).flatten().tolist():
        lo = max(0, i - window)
        m[lo:i + window] = MODES.index("grasp") if bool(closed[i]) else MODES.index("release")
    return m


__all__ = ["gripper_events", "self_modes", "self_targets"]
