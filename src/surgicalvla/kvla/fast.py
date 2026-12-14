from __future__ import annotations

import math

import torch
from torch import Tensor


def dct_matrix(n: int, device=None, dtype=torch.float32) -> Tensor:
    k = torch.arange(n, device=device, dtype=dtype)[:, None]
    i = torch.arange(n, device=device, dtype=dtype)[None]
    m = torch.cos(math.pi / n * (i + 0.5) * k) * math.sqrt(2 / n)
    m[0] = m[0] / math.sqrt(2)
    return m


class DCTActionTokenizer:
    def __init__(self, horizon: int, action_dim: int, n_coef: int = 8, scale: float = 10.0, max_level: int = 127):
        self.horizon, self.action_dim, self.n_coef = horizon, action_dim, n_coef
        self.scale, self.max_level = scale, max_level

    @property
    def vocab_size(self) -> int:
        return 2 * self.max_level + 1

    @property
    def num_tokens(self) -> int:
        return self.n_coef * self.action_dim

    def encode(self, actions: Tensor) -> Tensor:
        d = dct_matrix(self.horizon, actions.device, actions.dtype)[: self.n_coef]
        coef = torch.einsum("kh,bhd->bdk", d, actions)
        q = torch.round(coef * self.scale).clamp(-self.max_level, self.max_level).long()
        return (q + self.max_level).flatten(1)

    def decode(self, tokens: Tensor) -> Tensor:
        q = (tokens.view(tokens.shape[0], self.action_dim, self.n_coef) - self.max_level).float() / self.scale
        d = dct_matrix(self.horizon, tokens.device)[: self.n_coef]
        return torch.einsum("kh,bdk->bhd", d, q)


__all__ = ["DCTActionTokenizer", "dct_matrix"]
