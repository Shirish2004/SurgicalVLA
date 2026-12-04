from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


class BatchImageAugment:
    def __init__(self, crop_scale: float = 0.9, rotate_deg: float = 5.0, brightness: float = 0.2, contrast: float = 0.2,
                 saturation: float = 0.2, hue: float = 0.05, keys: list[str] | None = None, prob: float = 1.0):
        self.crop_scale = float(crop_scale)
        self.rotate = math.radians(rotate_deg)
        self.brightness, self.contrast, self.saturation, self.hue = brightness, contrast, saturation, hue
        self.keys = keys
        self.prob = float(prob)

    @classmethod
    def from_config(cls, cfg: dict | None, keys: list[str]) -> BatchImageAugment | None:
        if not cfg or not cfg.get("enabled", False):
            return None
        kw = {k: v for k, v in cfg.items() if k != "enabled"}
        return cls(keys=kw.pop("keys", None) or keys, **kw)

    def geometric(self, x: Tensor) -> Tensor:
        b = x.shape[0]
        dev = x.device
        side = torch.sqrt(torch.empty(b, device=dev).uniform_(self.crop_scale, 1.0))
        cx = (1 - side) * torch.empty(b, device=dev).uniform_(-1, 1)
        cy = (1 - side) * torch.empty(b, device=dev).uniform_(-1, 1)
        th = torch.empty(b, device=dev).uniform_(-self.rotate, self.rotate)
        c, s = torch.cos(th) * side, torch.sin(th) * side
        theta = torch.stack([torch.stack([c, -s, cx], -1), torch.stack([s, c, cy], -1)], 1)
        grid = F.affine_grid(theta.to(x.dtype), list(x.shape), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    def photometric(self, x: Tensor) -> Tensor:
        b = x.shape[0]
        dev = x.device

        def u(m: float) -> Tensor:
            return torch.empty(b, 1, 1, 1, device=dev).uniform_(1 - m, 1 + m).to(x.dtype)

        x = x * u(self.brightness)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * u(self.contrast) + mean
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = (x - gray) * u(self.saturation) + gray
        if self.hue > 0:
            x = self._hue(x, torch.empty(b, device=dev).uniform_(-self.hue, self.hue))
        return x.clamp(0, 1)

    @staticmethod
    def _hue(x: Tensor, shift: Tensor) -> Tensor:
        ang = (shift * 2 * math.pi)[:, None, None]
        c, s = torch.cos(ang), torch.sin(ang)
        k = 1 / math.sqrt(3)
        one = torch.ones_like(c)
        rows = [
            [c + (1 - c) / 3, (1 - c) / 3 - k * s, (1 - c) / 3 + k * s],
            [(1 - c) / 3 + k * s, c + (1 - c) / 3, (1 - c) / 3 - k * s],
            [(1 - c) / 3 - k * s, (1 - c) / 3 + k * s, c + (1 - c) / 3],
        ]
        m = torch.cat([torch.cat(r, -1) for r in rows], -2) * one
        return torch.einsum("bij,bjhw->bihw", m.to(x.dtype), x[:, :3]).contiguous()

    def __call__(self, batch: dict) -> dict:
        for k in self.keys or []:
            x = batch.get(k)
            if not torch.is_tensor(x) or x.dim() != 4:
                continue
            x0 = x
            y = self.photometric(self.geometric(x.float())).to(x0.dtype)
            if self.prob < 1.0:
                keep = (torch.rand(x.shape[0], device=x.device) >= self.prob)[:, None, None, None]
                y = torch.where(keep, x0, y)
            batch[k] = y
        return batch


__all__ = ["BatchImageAugment"]
