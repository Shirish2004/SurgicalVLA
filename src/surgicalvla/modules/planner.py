"""Planner over the VLM prefix: multi-horizon anticipation, hindsight sub-goals, indicators.

A small trainable transformer decoder whose queries read the (frozen) VLM prefix outputs plus
a compact state-summary token and an orientation token. Its predictions are fed back to the
action expert as context tokens prepended to the action suffix, so the expert can act on them
even though the VLM is frozen. Orientation also conditions every expert layer by FiLM.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from surgicalvla.modules.aux_heads import weighted_mean
from surgicalvla.modules.orientation import geodesic_loss_6d, matrix_to_rotation_6d, to_matrix

POS_SCALE = 10.0


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class OrientationContext(nn.Module):
    """``o = [rot6d(R_eef), valid · object orientation descriptors]`` from the raw proprio state."""

    def __init__(self, rot_slice: list[int], rot_format: str, num_objects: int, orient_dim: int, use_objects: bool,
                 max_state_dim: int):
        super().__init__()
        self.rot_slice = tuple(rot_slice)
        self.rot_format = rot_format
        self.num_objects = num_objects if use_objects else 0
        self.orient_dim = orient_dim
        self.dim = 6 + self.num_objects * orient_dim
        self.register_buffer("state_mean", torch.zeros(max_state_dim), persistent=True)
        self.register_buffer("state_std", torch.ones(max_state_dim), persistent=True)

    @torch.no_grad()
    def set_state_stats(self, mean: Tensor, std: Tensor) -> None:
        n = min(len(mean), len(self.state_mean))
        self.state_mean[:n] = torch.as_tensor(mean, dtype=self.state_mean.dtype)[:n]
        self.state_std[:n] = torch.as_tensor(std, dtype=self.state_std.dtype)[:n]

    def eef_rot6d(self, state: Tensor) -> Tensor:
        if self.rot_format == "none" or not self.rot_slice:
            return state.new_zeros(state.shape[0], 6)
        a, b = self.rot_slice
        raw = state[:, a:b].float() * self.state_std[a:b] + self.state_mean[a:b]
        return matrix_to_rotation_6d(to_matrix(raw, self.rot_format))

    def forward(self, state: Tensor, obj_orient: Tensor | None = None, obj_valid: Tensor | None = None) -> Tensor:
        parts = [self.eef_rot6d(state)]
        if self.num_objects:
            if obj_orient is None:
                parts.append(state.new_zeros(state.shape[0], self.num_objects * self.orient_dim))
            else:
                v = obj_valid.to(obj_orient.dtype)[..., None] if obj_valid is not None else 1.0
                parts.append((obj_orient * v).flatten(1).float())
        return torch.cat(parts, dim=-1)


class ExpertFiLM(nn.Module):
    """``h <- h (1 + γ_l) + β_l`` on the input norm of every action-expert layer (zero-init: identity)."""

    def __init__(self, ctx_dim: int, hidden: int, norms: list[nn.Module], width: int = 256):
        super().__init__()
        self.hidden, self.n = hidden, len(norms)
        self.net = _mlp(ctx_dim, width, 2 * hidden * self.n)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self._gb: Tensor | None = None
        self._handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(norms)]

    def set_context(self, ctx: Tensor | None) -> None:
        self._gb = None if ctx is None else self.net(ctx.to(self.net[0].weight.dtype)).view(-1, self.n, 2, self.hidden)

    def _hook(self, i: int):
        def fn(_module, _inputs, out):
            gb = self._gb
            if gb is None or out.shape[0] != gb.shape[0]:
                return out
            g, b = gb[:, i, 0, None, :].to(out.dtype), gb[:, i, 1, None, :].to(out.dtype)
            return out * (1 + g) + b
        return fn


class FuturePlanner(nn.Module):
    def __init__(self, vlm_dim: int, expert_dim: int, horizons: list[int], num_phases: int, mem_dim: int,
                 orient_dim: int = 0, width: int = 512, layers: int = 2, heads: int = 8, subgoal: bool = True,
                 feedback_anticipation: bool = True, feedback_subgoal: bool = True, latent_dim: int | None = None):
        super().__init__()
        self.horizons = list(horizons)
        self.num_phases = num_phases
        a = len(horizons)
        self.n_subgoal = 1 if subgoal else 0
        self.memory_in = nn.Sequential(nn.LayerNorm(vlm_dim), nn.Linear(vlm_dim, width))
        self.state_in = nn.Linear(mem_dim, width)
        self.orient_in = nn.Linear(orient_dim, width) if orient_dim else None
        self.queries = nn.Parameter(torch.randn(a + self.n_subgoal + 1, width) * 0.02)
        layer = nn.TransformerDecoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.antic = _mlp(width, width, 3 + 6 + 1)
        self.antic_latent = _mlp(width, width, latent_dim or vlm_dim)
        self.sub = _mlp(width, width, 3 + 6 + 1 + num_phases + 1) if subgoal else None
        self.ind = _mlp(width, width, 3 + num_phases)
        self.fb_antic = nn.Linear(10, expert_dim) if feedback_anticipation else None
        self.fb_sub = nn.Linear(11 + num_phases, expert_dim) if subgoal and feedback_subgoal else None
        self.horizon_emb = nn.Parameter(torch.randn(a + self.n_subgoal, expert_dim) * 0.02)

    def forward(self, prefix_out: Tensor, prefix_pad: Tensor, memory: Tensor, orient: Tensor | None = None) -> dict[str, Tensor]:
        dtype = self.queries.dtype
        mem = [self.memory_in(prefix_out.to(dtype)), self.state_in(memory.to(dtype))[:, None]]
        pad = [~prefix_pad.bool(), prefix_pad.new_zeros(prefix_pad.shape[0], 1, dtype=torch.bool)]
        if self.orient_in is not None and orient is not None:
            mem.append(self.orient_in(orient.to(dtype))[:, None])
            pad.append(pad[-1])
        q = self.queries[None].expand(prefix_out.shape[0], -1, -1)
        h = self.decoder(q, torch.cat(mem, 1), memory_key_padding_mask=torch.cat(pad, 1))
        a = len(self.horizons)
        ant = self.antic(h[:, :a])
        out = {"antic_pos": ant[..., :3], "antic_rot": ant[..., 3:9], "antic_grip": ant[..., 9],
               "antic_latent": self.antic_latent(h[:, :a]), "ind": self.ind(h[:, -1])}
        if self.sub is not None:
            out["sub"] = self.sub(h[:, a])
        return out

    def feedback(self, pred: dict[str, Tensor], stopgrad: bool = False, ablation: str = "none") -> Tensor | None:
        toks = []
        a = len(self.horizons)
        if self.fb_antic is not None:
            feat = torch.cat([pred["antic_pos"], pred["antic_rot"], torch.sigmoid(pred["antic_grip"])[..., None]], -1)
            toks.append(self.fb_antic(feat.detach() if stopgrad else feat) + self.horizon_emb[:a])
        if self.fb_sub is not None:
            s = pred["sub"]
            p = self.num_phases
            feat = torch.cat([s[..., :10], s[..., 10:10 + p].softmax(-1), torch.sigmoid(s[..., 10 + p:])], -1)
            toks.append((self.fb_sub(feat.detach() if stopgrad else feat) + self.horizon_emb[a])[:, None])
        if not toks:
            return None
        t = torch.cat(toks, 1)
        if ablation == "zero":
            return torch.zeros_like(t)
        if ablation == "shuffle":
            return t.roll(1, 0)
        return t

    def indicators(self, pred: dict[str, Tensor]) -> dict[str, Tensor]:
        ind = pred["ind"].float()
        return {"progress": torch.sigmoid(ind[:, 0]), "time_to_subgoal": torch.sigmoid(ind[:, 1]),
                "subgoal_complete": torch.sigmoid(ind[:, 2]), "phase": ind[:, 3:].softmax(-1)}

    def memory_from(self, pred: dict[str, Tensor]) -> Tensor:
        i = self.indicators(pred)
        one = torch.ones_like(i["progress"])[:, None]
        return torch.cat([i["progress"][:, None], i["phase"], i["subgoal_complete"][:, None], one], -1)

    def losses(self, pred: dict[str, Tensor], demo: dict[str, Tensor], *, anticipation: bool, orientation: bool,
               subgoal: bool, indicators: bool, future_latent: Tensor | None = None, latent_horizon: int | None = None) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        valid = demo["demo.valid"].float()
        hv = demo["demo.horizon_valid"].float() * valid[:, None]
        rv = valid * demo["demo.rot_valid"].float()
        if anticipation:
            pos = F.smooth_l1_loss(pred["antic_pos"].float(), demo["demo.future_pos"].float() * POS_SCALE, reduction="none").mean(-1)
            out["antic_pos_loss"] = weighted_mean(pos, hv)
            bce = F.binary_cross_entropy_with_logits(pred["antic_grip"].float(), demo["demo.grip_event"].float(), reduction="none")
            out["antic_grip_loss"] = weighted_mean(bce, valid[:, None].expand_as(bce))
            if future_latent is not None and latent_horizon in self.horizons:
                k = self.horizons.index(latent_horizon)
                cos = F.cosine_similarity(pred["antic_latent"][:, k].float(), future_latent.float().detach(), dim=-1)
                out["antic_latent_loss"] = (1 - cos).mean()
        if (anticipation or orientation) and bool(rv.any()):
            geo = geodesic_loss_6d(pred["antic_rot"], demo["demo.future_rot6d"])
            out["orient_future_rot_loss"] = weighted_mean(geo, hv * rv[:, None])
        if subgoal and "sub" in pred:
            s, p = pred["sub"].float(), self.num_phases
            out["subgoal_pos_loss"] = weighted_mean(
                F.smooth_l1_loss(s[:, :3], demo["demo.subgoal_pos"].float() * POS_SCALE, reduction="none").mean(-1), valid)
            if bool(rv.any()):
                out["subgoal_rot_loss"] = weighted_mean(geodesic_loss_6d(s[:, 3:9], demo["demo.subgoal_rot6d"]), rv)
            out["subgoal_time_loss"] = weighted_mean((torch.sigmoid(s[:, 9]) - demo["demo.time_to_subgoal"].float()) ** 2, valid)
            out["subgoal_phase_loss"] = weighted_mean(
                F.cross_entropy(s[:, 10:10 + p], demo["demo.subgoal_phase"].long(), reduction="none"), valid)
            out["subgoal_complete_loss"] = weighted_mean(F.binary_cross_entropy_with_logits(
                s[:, 10 + p], demo["demo.subgoal_complete"].float(), reduction="none"), valid)
        if indicators:
            ind = pred["ind"].float()
            out["ind_progress_loss"] = weighted_mean((torch.sigmoid(ind[:, 0]) - demo["demo.progress"].float()) ** 2, valid)
            out["ind_time_loss"] = weighted_mean((torch.sigmoid(ind[:, 1]) - demo["demo.time_to_subgoal"].float()) ** 2, valid)
            out["ind_complete_loss"] = weighted_mean(F.binary_cross_entropy_with_logits(
                ind[:, 2], demo["demo.subgoal_complete"].float(), reduction="none"), valid)
            out["ind_phase_loss"] = weighted_mean(F.cross_entropy(ind[:, 3:], demo["demo.phase"].long(), reduction="none"), valid)
        return out


class StallMonitor:
    """Inference-time stall indicator from the predicted progress: chunks since progress last advanced."""

    def __init__(self, min_gain: float = 0.02, patience: int = 2):
        self.min_gain, self.patience = min_gain, patience
        self.reset()

    def reset(self) -> None:
        self.best: Tensor | None = None
        self.since: Tensor | None = None

    def update(self, progress: Tensor) -> Tensor:
        p = progress.detach().float().cpu()
        if self.best is None or self.best.shape != p.shape:
            self.best, self.since = p.clone(), torch.zeros_like(p)
        gained = p > self.best + self.min_gain
        self.best = torch.where(gained, p, self.best)
        self.since = torch.where(gained, torch.zeros_like(self.since), self.since + 1)
        return (self.since >= self.patience).float()


__all__ = ["ExpertFiLM", "FuturePlanner", "OrientationContext", "POS_SCALE", "StallMonitor"]
