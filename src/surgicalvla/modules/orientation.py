"""Continuous, symmetry-aware orientation encodings and losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from surgicalvla.modules.object_encoder import geodesic_rotation_angle, rotation_6d_to_matrix

ROT_FORMATS = ("axis_angle", "quat", "none")


def axis_angle_to_matrix(aa: Tensor) -> Tensor:
    angle = aa.norm(dim=-1, keepdim=True)
    axis = aa / angle.clamp_min(1e-8)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(*aa.shape[:-1], 3, 3)
    s, c = torch.sin(angle)[..., None], torch.cos(angle)[..., None]
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand_as(k)
    return eye + s * k + (1 - c) * (k @ k)


def quat_to_matrix(q: Tensor) -> Tensor:
    x, y, z, w = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)


def matrix_to_rotation_6d(r: Tensor) -> Tensor:
    return torch.cat([r[..., :, 0], r[..., :, 1]], dim=-1)


def to_matrix(rot: Tensor, fmt: str) -> Tensor:
    if fmt == "axis_angle":
        return axis_angle_to_matrix(rot)
    if fmt == "quat":
        return quat_to_matrix(rot)
    raise ValueError(f"no rotation in format {fmt!r}")


def headless_axis(v: Tensor) -> Tensor:
    v = F.normalize(v, dim=-1, eps=1e-8)
    i, j = torch.triu_indices(3, 3)
    return (v[..., :, None] * v[..., None, :])[..., i, j]


def headless_angle(theta: Tensor) -> Tensor:
    return torch.stack([torch.cos(2 * theta), torch.sin(2 * theta)], dim=-1)


def headless_axis_loss(pred: Tensor, target: Tensor) -> Tensor:
    cos = (F.normalize(pred, dim=-1, eps=1e-8) * F.normalize(target, dim=-1, eps=1e-8)).sum(-1)
    return 1 - cos.pow(2)


def geodesic_loss_6d(pred_6d: Tensor, target_6d: Tensor) -> Tensor:
    return geodesic_rotation_angle(rotation_6d_to_matrix(pred_6d.float()), rotation_6d_to_matrix(target_6d.float()))


def axis_in_frame(r: Tensor, v: Tensor) -> Tensor:
    return (r.transpose(-1, -2) @ v[..., None])[..., 0]


__all__ = ["ROT_FORMATS", "axis_angle_to_matrix", "axis_in_frame", "geodesic_loss_6d", "headless_angle", "headless_axis",
           "headless_axis_loss", "matrix_to_rotation_6d", "quat_to_matrix", "to_matrix"]
