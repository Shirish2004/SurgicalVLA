from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def mask_moments(mask: Tensor, eps: float = 1e-6) -> Tensor:
    h, w = mask.shape[-2:]
    m = mask.float()
    ys = torch.linspace(-1, 1, h, device=m.device)[:, None].expand(h, w)
    xs = torch.linspace(-1, 1, w, device=m.device)[None, :].expand(h, w)
    area = m.sum((-2, -1))
    a = area.clamp_min(eps)
    cx, cy = (m * xs).sum((-2, -1)) / a, (m * ys).sum((-2, -1)) / a
    dx, dy = xs - cx[..., None, None], ys - cy[..., None, None]
    mxx, myy, mxy = (m * dx * dx).sum((-2, -1)) / a, (m * dy * dy).sum((-2, -1)) / a, (m * dx * dy).sum((-2, -1)) / a
    theta = 0.5 * torch.atan2(2 * mxy, mxx - myy)
    spread = torch.sqrt(((mxx - myy) ** 2 + 4 * mxy**2).clamp_min(0))
    elong = spread / (mxx + myy).clamp_min(eps)
    ux, uy = torch.cos(theta), torch.sin(theta)
    proj = dx * ux[..., None, None] + dy * uy[..., None, None]
    skew = (m * proj**3).sum((-2, -1)) / a / ((mxx + myy).clamp_min(eps) ** 1.5)
    present = (area > 0).float()
    frac = area / (h * w)
    feats = torch.stack([present, frac.sqrt(), cx, cy, torch.cos(2 * theta), torch.sin(2 * theta), elong,
                         torch.tanh(skew) * ux, torch.tanh(skew) * uy], -1)
    return feats * present[..., None]


def specular_mask(images: Tensor, value: float = 0.92, saturation: float = 0.2) -> Tensor:
    mx, mn = images.max(-3).values, images.min(-3).values
    sat = (mx - mn) / mx.clamp_min(1e-6)
    return (mx > value) & (sat < saturation)


MOMENT_DIM = 9


class ClassicalTokens(nn.Module):
    def __init__(self, width: int, pose_dim: int = 9, max_masks: int = 4, use_specular: bool = True,
                 pool: int = 64):
        super().__init__()
        self.max_masks, self.use_specular, self.pool = max_masks, use_specular, pool
        self.pose = nn.Sequential(nn.Linear(pose_dim, width), nn.GELU(), nn.Linear(width, width))
        self.mask = nn.Sequential(nn.Linear(MOMENT_DIM + max_masks, width), nn.GELU(), nn.Linear(width, width))
        self.view = nn.Embedding(8, width)
        for head in (self.pose[-1], self.mask[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, pose: Tensor, images: Tensor, masks: Tensor | None = None) -> Tensor:
        b, v = images.shape[:2]
        tokens = [self.pose(pose)[:, None]]
        small = F.interpolate(images.flatten(0, 1), size=(self.pool, self.pool), mode="area").view(b, v, 3, self.pool, self.pool)
        groups = []
        if self.use_specular:
            groups.append(specular_mask(small)[:, :, None])
        if masks is not None:
            m = F.interpolate(masks.flatten(0, 1).float(), size=(self.pool, self.pool), mode="nearest")
            groups.append(m.view(b, v, masks.shape[2], self.pool, self.pool)[:, :, : self.max_masks - int(self.use_specular)] > 0.5)
        if groups:
            g = torch.cat(groups, 2)
            k = g.shape[2]
            feats = mask_moments(g)
            slot = F.one_hot(torch.arange(k, device=g.device), self.max_masks).float().expand(b, v, k, -1)
            t = self.mask(torch.cat([feats, slot], -1)) + self.view(torch.arange(v, device=g.device))[None, :, None]
            tokens.append(t.flatten(1, 2))
        return torch.cat(tokens, 1)


__all__ = ["ClassicalTokens", "MOMENT_DIM", "mask_moments", "specular_mask"]
