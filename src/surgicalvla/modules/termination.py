from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from surgicalvla.modules.aux_heads import weighted_mean


class TerminationHead(nn.Module):
    def __init__(self, vlm_dim: int, state_dim: int, width: int = 256, window: int = 10, action_dim: int = 32):
        super().__init__()
        self.window = int(window)
        self.register_buffer("act_mean", torch.zeros(action_dim))
        self.register_buffer("act_std", torch.ones(action_dim))
        self.norm = nn.LayerNorm(vlm_dim)
        self.net = nn.Sequential(nn.Linear(vlm_dim + state_dim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 3))

    def forward(self, prefix_out: Tensor, prefix_pad: Tensor, state: Tensor) -> dict[str, Tensor]:
        dtype = self.net[0].weight.dtype
        m = prefix_pad[..., None].to(prefix_out.dtype)
        pooled = (prefix_out * m).sum(1) / m.sum(1).clamp_min(1)
        h = self.net(torch.cat([self.norm(pooled.to(dtype)), state.to(dtype)], -1)).float()
        return {"progress": h[:, 0], "done": h[:, 1], "has_next": h[:, 2]}

    @torch.no_grad()
    def set_action_stats(self, mean, std) -> None:
        for buf, val in ((self.act_mean, mean), (self.act_std, std)):
            v = torch.as_tensor(val, dtype=buf.dtype).reshape(-1)
            n = min(len(v), len(buf))
            buf[:n] = v[:n]

    @staticmethod
    def probabilities(pred: dict[str, Tensor]) -> dict[str, Tensor]:
        return {k: torch.sigmoid(v) for k, v in pred.items()}

    def losses(self, pred: dict[str, Tensor], demo: dict[str, Tensor]) -> dict[str, Tensor]:
        valid = demo["demo.valid"].float()
        done = (demo["demo.frames_left"].float() <= self.window).float()
        return {
            "term_progress_loss": weighted_mean((torch.sigmoid(pred["progress"]) - demo["demo.progress"].float()) ** 2, valid),
            "term_done_loss": weighted_mean(F.binary_cross_entropy_with_logits(pred["done"], done, reduction="none"), valid),
            "term_next_loss": weighted_mean(
                F.binary_cross_entropy_with_logits(pred["has_next"], demo["demo.has_next"].float(), reduction="none"), valid),
        }


class HaltController:
    def __init__(self, threshold: float = 0.9, patience: int = 2):
        self.threshold, self.patience = float(threshold), int(patience)
        self.reset()

    def reset(self) -> None:
        self.count: Tensor | None = None

    def update(self, p_done: Tensor) -> Tensor:
        p = p_done.detach().float().cpu()
        if self.count is None or self.count.shape != p.shape:
            self.count = torch.zeros_like(p)
        self.count = torch.where(p > self.threshold, self.count + 1, torch.zeros_like(self.count))
        return self.count >= self.patience


def hold_chunk(chunk: Tensor, action_mean: Tensor, action_std: Tensor, gripper_dims: list[int]) -> Tensor:
    n = min(chunk.shape[-1], action_mean.shape[0])
    hold = chunk.clone()
    zero = (-action_mean[:n] / action_std[:n].clamp_min(1e-8)).to(chunk.dtype)
    keep = [d for d in gripper_dims if d < n]
    grip = chunk[..., keep].clone()
    hold[..., :n] = zero
    if keep:
        hold[..., keep] = grip[:, :1].expand_as(grip)
    return hold


__all__ = ["HaltController", "TerminationHead", "hold_chunk"]
