from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def time_embedding(eta: Tensor, dim: int, min_period: float = 4e-3, max_period: float = 4.0) -> Tensor:
    half = dim // 2
    frac = torch.linspace(0, 1, half, device=eta.device, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** frac
    ang = 2 * math.pi * eta.float()[:, None] / period[None]
    return torch.cat([ang.sin(), ang.cos()], -1)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, kv_width: int | None = None):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(kv_width or width, 2 * width)
        self.o = nn.Linear(width, width)

    def project_kv(self, memory: Tensor) -> tuple[Tensor, Tensor]:
        b, n, _ = memory.shape
        k, v = self.kv(memory).view(b, n, 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x: Tensor, kv: tuple[Tensor, Tensor], mask: Tensor | None = None) -> Tensor:
        b, n, d = x.shape
        q = self.q(x).view(b, n, self.heads, -1).transpose(1, 2)
        attn_mask = None if mask is None else mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=attn_mask)
        return self.o(y.transpose(1, 2).reshape(b, n, d))


class ExpertBlock(nn.Module):
    def __init__(self, width: int, heads: int, memory_width: int):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.self_attn = Attention(width, heads)
        self.cross_attn = Attention(width, heads, memory_width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: Tensor, memory_kv: tuple[Tensor, Tensor], memory_mask: Tensor) -> Tensor:
        h = self.n1(x)
        x = x + self.self_attn(h, self.self_attn.project_kv(h))
        x = x + self.cross_attn(self.n2(x), memory_kv, memory_mask)
        return x + self.mlp(self.n3(x))


class ActionExpert(nn.Module):
    def __init__(self, action_dim: int, horizon: int, memory_width: int, width: int = 512, layers: int = 6,
                 heads: int = 8, n_cond: int = 3):
        super().__init__()
        self.width, self.horizon = width, horizon
        self.action_in = nn.Linear(action_dim, width)
        self.time_mlp = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.position = nn.Parameter(torch.zeros(1, horizon + n_cond, width))
        self.blocks = nn.ModuleList(ExpertBlock(width, heads, memory_width) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.action_out = nn.Linear(width, action_dim)
        nn.init.normal_(self.position, std=0.02)

    def cache(self, memory: Tensor) -> list[tuple[Tensor, Tensor]]:
        return [blk.cross_attn.project_kv(memory) for blk in self.blocks]

    def forward(self, x: Tensor, eta: Tensor, cond: Tensor, kv_cache: list[tuple[Tensor, Tensor]],
                memory_mask: Tensor) -> Tensor:
        a = self.action_in(x)
        t = time_embedding(eta, self.width).to(a.dtype)[:, None].expand_as(a)
        a = self.time_mlp(torch.cat([a, t], -1))
        h = torch.cat([cond, a], 1) + self.position[:, : cond.shape[1] + a.shape[1]]
        for blk, kv in zip(self.blocks, kv_cache):
            h = blk(h, kv, memory_mask)
        return self.action_out(self.norm(h[:, cond.shape[1]:]))


__all__ = ["ActionExpert", "Attention", "ExpertBlock", "time_embedding"]
