from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from surgicalvla.kvla.value import (DistributionalValueHead, improvement_indicator, mc_advantage, normalise_returns,
                                    nstep_advantage, returns_to_go, sparse_rewards)


@dataclass
class Episode:
    task: int
    length: int
    success: bool
    intervention: Tensor | None = None


@dataclass
class RecapConfig:
    fail_cost: float | None = None
    n_bins: int = 201
    n_step: int | None = 50
    top_fraction: float = 0.3
    indicator_dropout: float = 0.3


class ValueModel(nn.Module):
    def __init__(self, backbone: nn.Module, n_bins: int = 201):
        super().__init__()
        self.backbone = backbone
        self.head = DistributionalValueHead(backbone.width, n_bins)

    def logits(self, batch: dict[str, Tensor]) -> Tensor:
        x, mask = self.backbone(batch["images"], batch["tokens"], batch["token_mask"], batch["state"])
        m = mask[..., None].to(x.dtype)
        return self.head((x * m).sum(1) / m.sum(1).clamp_min(1))

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        loss = self.head.loss(self.logits(batch), batch["return"])
        return loss, {"value_ce": float(loss.detach())}

    @torch.no_grad()
    def value(self, batch: dict[str, Tensor]) -> Tensor:
        return self.head.expectation(self.logits(batch))


def max_lengths(episodes: list[Episode]) -> dict[int, int]:
    out: dict[int, int] = {}
    for e in episodes:
        out[e.task] = max(out.get(e.task, 0), e.length)
    return out


def episode_targets(episodes: list[Episode], cfg: RecapConfig) -> tuple[list[Tensor], list[Tensor]]:
    lmax = max_lengths(episodes)
    rewards, returns = [], []
    for e in episodes:
        cost = cfg.fail_cost if cfg.fail_cost is not None else float(lmax[e.task])
        r = sparse_rewards(e.length, e.success, cost)
        rewards.append(r / (lmax[e.task] + cost))
        returns.append(normalise_returns(returns_to_go(r), lmax[e.task], cost))
    return rewards, returns


def advantages(rewards: list[Tensor], values: list[Tensor], n_step: int | None) -> list[Tensor]:
    return [mc_advantage(r, v) if n_step is None else nstep_advantage(r, v, n_step) for r, v in zip(rewards, values)]


def indicators(episodes: list[Episode], adv: list[Tensor], cfg: RecapConfig,
               generator: torch.Generator | None = None) -> tuple[list[Tensor], dict[int, float]]:
    tasks = torch.cat([torch.full((len(a),), e.task) for e, a in zip(episodes, adv)])
    flat = torch.cat(adv)
    thr = {int(k): float(torch.quantile(flat[tasks == k].float(), 1 - cfg.top_fraction)) for k in tasks.unique()}
    out = []
    for e, a in zip(episodes, adv):
        out.append(improvement_indicator(a, torch.full_like(a, thr[e.task]), e.intervention, 0.0, generator))
    return out, thr


def from_anchor(anchor: nn.Module) -> nn.Module:
    return copy.deepcopy(anchor)


__all__ = ["Episode", "RecapConfig", "ValueModel", "advantages", "episode_targets", "from_anchor", "indicators",
           "max_lengths"]
