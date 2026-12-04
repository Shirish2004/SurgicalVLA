from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from surgicalvla.modules.orientation import axis_angle_to_matrix, to_matrix


def tool_axis_angle(r: Tensor, axis: Tensor) -> Tensor:
    z = r[..., :, 2]
    cos = (z * axis.to(z.dtype)).sum(-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos)


class OrientationBoundary(nn.Module):
    def __init__(self, action_dim: int, state_dim: int, rot_slice: list[int], rot_format: str, rot_dims: list[int],
                 rot_scale: float = 0.5, margin_deg: float = 5.0):
        super().__init__()
        self.rot_slice = tuple(rot_slice)
        self.rot_format = rot_format
        self.rot_dims = list(rot_dims)
        self.rot_scale = float(rot_scale)
        self.margin = math.radians(margin_deg)
        self.register_buffer("axis", torch.tensor([0.0, 0.0, -1.0]))
        self.register_buffer("cone", torch.tensor(math.pi))
        self.register_buffer("act_lo", torch.full((action_dim,), -1e6))
        self.register_buffer("act_hi", torch.full((action_dim,), 1e6))
        self.register_buffer("act_mean", torch.zeros(action_dim))
        self.register_buffer("act_std", torch.ones(action_dim))
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("fitted", torch.tensor(0.0))

    @torch.no_grad()
    def set_stats(self, state_mean=None, state_std=None, act_mean=None, act_std=None) -> None:
        for buf, val in ((self.state_mean, state_mean), (self.state_std, state_std),
                         (self.act_mean, act_mean), (self.act_std, act_std)):
            if val is not None:
                v = torch.as_tensor(np.asarray(val), dtype=buf.dtype).reshape(-1)
                n = min(len(v), len(buf))
                buf[:n] = v[:n]

    @torch.no_grad()
    def fit(self, trajectories: dict[int, tuple[np.ndarray, np.ndarray]], quantile: float = 0.995) -> dict[str, float]:
        a, b = self.rot_slice
        states = np.concatenate([s for s, _ in trajectories.values()])
        actions = np.concatenate([act for _, act in trajectories.values()])
        r = to_matrix(torch.as_tensor(states[:, a:b], dtype=torch.float64), self.rot_format)
        z = r[:, :, 2]
        axis = z.mean(0)
        axis = axis / axis.norm().clamp_min(1e-8)
        ang = tool_axis_angle(r, axis).numpy()
        self.axis.copy_(axis.float())
        self.cone.fill_(float(np.quantile(ang, quantile)) + self.margin)
        n = min(actions.shape[1], len(self.act_lo))
        self.act_lo[:n] = torch.as_tensor(np.quantile(actions, 1 - quantile, axis=0)[:n]).float()
        self.act_hi[:n] = torch.as_tensor(np.quantile(actions, quantile, axis=0)[:n]).float()
        self.fitted.fill_(1.0)
        return {"cone_deg": math.degrees(float(self.cone)), "frames": int(len(states))}

    def start_rotation(self, state: Tensor) -> Tensor:
        a, b = self.rot_slice
        raw = state[:, a:b].float() * self.state_std[a:b] + self.state_mean[a:b]
        return to_matrix(raw, self.rot_format)

    def raw_actions(self, norm: Tensor) -> Tensor:
        n = min(norm.shape[-1], len(self.act_mean))
        return norm[..., :n].float() * self.act_std[:n] + self.act_mean[:n]

    def rollout(self, r0: Tensor, raw: Tensor) -> Tensor:
        omega = raw[..., self.rot_dims] * self.rot_scale
        steps = axis_angle_to_matrix(omega)
        out, r = [], r0
        for k in range(steps.shape[1]):
            r = steps[:, k] @ r
            out.append(r)
        return torch.stack(out, 1)

    def loss(self, actions_hat: Tensor, state: Tensor, weight: Tensor, is_pad: Tensor | None = None) -> dict[str, Tensor]:
        raw = self.raw_actions(actions_hat)
        span = (self.act_hi - self.act_lo)[: raw.shape[-1]].clamp_min(1e-6)
        lo, hi = self.act_lo[: raw.shape[-1]], self.act_hi[: raw.shape[-1]]
        box = ((torch.relu(raw - hi) + torch.relu(lo - raw)) / span)[..., self.rot_dims].pow(2).sum(-1)
        ang = tool_axis_angle(self.rollout(self.start_rotation(state), raw), self.axis)
        cone = torch.relu(ang - self.cone).pow(2)
        valid = torch.ones_like(cone) if is_pad is None else (~is_pad).float()
        w = weight.float()[:, None] * valid
        denom = w.sum().clamp_min(1e-6)
        return {"boundary_box_loss": (box * w).sum() / denom, "boundary_cone_loss": (cone * w).sum() / denom}

    @torch.no_grad()
    def project(self, actions_norm: Tensor, state: Tensor, iters: int = 6) -> Tensor:
        out = actions_norm.clone()
        n = min(out.shape[-1], len(self.act_mean))
        raw = self.raw_actions(out)
        raw = torch.maximum(torch.minimum(raw, self.act_hi[:n]), self.act_lo[:n])
        r = self.start_rotation(state)
        for k in range(raw.shape[1]):
            omega = raw[:, k, self.rot_dims] * self.rot_scale
            scale = torch.ones(raw.shape[0], device=raw.device)
            cur = tool_axis_angle(r, self.axis)
            for i in range(iters + 1):
                cand = axis_angle_to_matrix(omega * scale[:, None]) @ r
                bad = (tool_axis_angle(cand, self.axis) > self.cone) & (tool_axis_angle(cand, self.axis) > cur)
                if not bool(bad.any()):
                    break
                scale = torch.where(bad, scale * 0.5 if i < iters else torch.zeros_like(scale), scale)
            raw[:, k, self.rot_dims] = raw[:, k, self.rot_dims] * scale[:, None]
            r = axis_angle_to_matrix(raw[:, k, self.rot_dims] * self.rot_scale) @ r
        out[..., :n] = ((raw - self.act_mean[:n]) / self.act_std[:n].clamp_min(1e-8)).to(out.dtype)
        return out


__all__ = ["OrientationBoundary", "tool_axis_angle"]
