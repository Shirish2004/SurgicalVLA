from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

IDENTITY_6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def rot6d_to_matrix(x: Tensor) -> Tensor:
    c1 = F.normalize(x[..., :3], dim=-1, eps=1e-8)
    b = x[..., 3:6] - (c1 * x[..., 3:6]).sum(-1, keepdim=True) * c1
    c2 = F.normalize(b, dim=-1, eps=1e-8)
    return torch.stack([c1, c2, torch.cross(c1, c2, dim=-1)], dim=-1)


def matrix_to_rot6d(r: Tensor) -> Tensor:
    return torch.cat([r[..., :, 0], r[..., :, 1]], dim=-1)


def hat(w: Tensor) -> Tensor:
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], dim=-1).reshape(*w.shape[:-1], 3, 3)


def vee(m: Tensor) -> Tensor:
    return torch.stack([m[..., 2, 1], m[..., 0, 2], m[..., 1, 0]], dim=-1)


def so3_exp(w: Tensor) -> Tensor:
    theta = w.norm(dim=-1, keepdim=True)[..., None]
    k = hat(w)
    small = theta < 1e-6
    t = theta.clamp_min(1e-6)
    a = torch.where(small, torch.ones_like(t), torch.sin(t) / t)
    b = torch.where(small, torch.full_like(t, 0.5), (1 - torch.cos(t)) / t**2)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(k)
    return eye + a * k + b * (k @ k)


def so3_log(r: Tensor) -> Tensor:
    cos = ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    theta = torch.acos(cos)[..., None]
    skew = vee(r - r.transpose(-1, -2)) / 2
    scale = torch.where(theta < 1e-4, torch.ones_like(theta), theta / torch.sin(theta))
    return skew * scale


def geodesic_angle(r1: Tensor, r2: Tensor) -> Tensor:
    m = r1.transpose(-1, -2) @ r2
    return torch.acos(((m.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7))


def compose_chunk(p0: Tensor, r0: Tensor, dp: Tensor, dr6d: Tensor, world: bool = False) -> tuple[Tensor, Tensor]:
    p = p0[:, None] + dp.cumsum(1)
    dr = rot6d_to_matrix(dr6d)
    rs, cur = [], r0
    for k in range(dr.shape[1]):
        cur = dr[:, k] @ cur if world else cur @ dr[:, k]
        rs.append(cur)
    return p, torch.stack(rs, 1)


def relative_chunk(p0: Tensor, r0: Tensor, p: Tensor, r: Tensor, world: bool = False) -> tuple[Tensor, Tensor]:
    prev_p = torch.cat([p0[:, None], p[:, :-1]], 1)
    prev_r = torch.cat([r0[:, None], r[:, :-1]], 1)
    rel = r @ prev_r.transpose(-1, -2) if world else prev_r.transpose(-1, -2) @ r
    return p - prev_p, matrix_to_rot6d(rel)


def axis_angle_to_matrix(aa: Tensor) -> Tensor:
    return so3_exp(aa)


def matrix_to_axis_angle(r: Tensor) -> Tensor:
    return so3_log(r)


__all__ = ["IDENTITY_6D", "axis_angle_to_matrix", "matrix_to_axis_angle", "compose_chunk", "geodesic_angle", "hat", "matrix_to_rot6d", "relative_chunk", "rot6d_to_matrix",
           "so3_exp", "so3_log", "vee"]
