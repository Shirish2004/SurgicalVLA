from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from surgicalvla.kvla.classical import ClassicalTokens
from surgicalvla.kvla.expert import ActionExpert, Attention
from surgicalvla.kvla.fast import DCTActionTokenizer
from surgicalvla.kvla.flow import NULL, POSITIVE, euler_sample, flow_loss, interpolate, sample_eta
from surgicalvla.kvla.prior import kinematic_prior, prior_confidence, source_sample
from surgicalvla.kvla.se3 import geodesic_angle, matrix_to_rot6d, rot6d_to_matrix


@dataclass
class KVLAConfig:
    action_dim: int = 10
    horizon: int = 50
    n_modes: int = 6
    expert_width: int = 512
    expert_layers: int = 6
    expert_heads: int = 8
    knowledge_insulation: bool = True
    heads_train_backbone: bool = False
    fast_aux: bool = True
    fast_coef: int = 8
    indicator_dropout: float = 0.3
    kinematic_prior: bool = True
    prior_dropout: float = 0.2
    prior_tolerance: float = 0.02
    prior_min_scale: float = 0.1
    target_scale: float = 0.1
    sigma_min: float = 0.005
    nll_beta: float = 0.5
    max_step: float | None = None
    pos_unit: float = 1.0
    world_frame: bool = False
    classical_tokens: bool = True
    classical_masks: int = 4
    grip_index: int = 9
    w_fast: float = 1.0
    w_target: float = 0.1
    w_mode: float = 0.05
    denoise_steps: int = 10
    cfg_beta: float = 1.0


class KVLA(nn.Module):
    def __init__(self, config: KVLAConfig, backbone: nn.Module):
        super().__init__()
        self.config = c = config
        self.backbone = backbone
        w = backbone.width
        self.expert = ActionExpert(c.action_dim, c.horizon, w, c.expert_width, c.expert_layers, c.expert_heads, n_cond=2)
        self.indicator = nn.Embedding(3, c.expert_width)
        self.target_in = nn.Linear(12, c.expert_width)
        self.pool = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.GELU())
        self.target_head = nn.Linear(w, 12)
        self.mode_head = nn.Linear(w, c.n_modes)
        self.tokenizer = DCTActionTokenizer(c.horizon, c.action_dim, c.fast_coef)
        if c.fast_aux:
            self.fast_queries = nn.Parameter(torch.randn(1, self.tokenizer.num_tokens, w) * 0.02)
            self.fast_indicator = nn.Embedding(3, w)
            self.fast_attn = Attention(w, 8 if w % 8 == 0 else 1)
            self.fast_out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, self.tokenizer.vocab_size))
        self.classical = ClassicalTokens(w, max_masks=c.classical_masks) if c.classical_tokens else None
        self.register_buffer("action_mean", torch.zeros(c.action_dim))
        self.register_buffer("action_std", torch.ones(c.action_dim))
        nn.init.zeros_(self.target_head.weight)
        nn.init.zeros_(self.target_head.bias)

    def set_action_stats(self, mean: Tensor, std: Tensor) -> None:
        self.action_mean.copy_(mean)
        self.action_std.copy_(std.clamp_min(1e-6))

    def normalise(self, a: Tensor) -> Tensor:
        return (a - self.action_mean) / self.action_std

    def denormalise(self, a: Tensor) -> Tensor:
        return a * self.action_std + self.action_mean

    def encode(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        extra = None
        if self.classical is not None:
            pose = torch.cat([batch["eef_pos"], matrix_to_rot6d(batch["eef_rot"])], -1).float()
            extra = self.classical(pose, batch["images"].float(), batch.get("masks"))
        return self.backbone(batch["images"], batch["tokens"], batch["token_mask"], batch["state"], extra)

    def heads(self, prefix: Tensor, mask: Tensor) -> dict[str, Tensor]:
        x = prefix if self.config.heads_train_backbone else prefix.detach()
        m = mask[..., None].to(x.dtype)
        pooled = self.pool((x * m).sum(1) / m.sum(1).clamp_min(1))
        t = self.target_head(pooled)
        identity = torch.tensor([1.0, 0, 0, 0, 1.0, 0], device=t.device, dtype=t.dtype)
        return {"target_dpos": t[:, :3] * self.config.target_scale, "target_rot6d": t[:, 3:9] + identity,
                "log_sigma": torch.log(self.config.sigma_min + t[:, 9:12].float().exp() * self.config.target_scale),
                "mode_logits": self.mode_head(pooled), "target_raw": t}

    def source(self, batch: dict[str, Tensor], heads: dict[str, Tensor], noise: Tensor, use_prior: Tensor) -> Tensor:
        c = self.config
        if not c.kinematic_prior:
            return noise
        p0, r0 = batch["eef_pos"], batch["eef_rot"]
        p_goal = p0 + heads["target_dpos"].detach()
        r_goal = r0 @ rot6d_to_matrix(heads["target_rot6d"].detach())
        grip = batch.get("gripper")
        mean = kinematic_prior(p0, r0, p_goal, r_goal, c.horizon, grip, batch.get("reach_steps"), c.max_step,
                               c.pos_unit, c.world_frame)
        if mean.shape[-1] < c.action_dim:
            mean = F.pad(mean, (0, c.action_dim - mean.shape[-1]))
        mean = self.normalise(mean[..., : c.action_dim])
        conf = prior_confidence(heads["log_sigma"].detach(), c.prior_tolerance) * use_prior.to(noise.dtype)
        return source_sample(mean, conf, noise, c.prior_min_scale)

    def condition(self, heads: dict[str, Tensor], indicator: Tensor) -> Tensor:
        t = self.target_in(heads["target_raw"].detach())
        return torch.stack([self.indicator(indicator), t], 1)

    def fast_loss(self, prefix: Tensor, mask: Tensor, indicator: Tensor, action_n: Tensor) -> Tensor:
        b = prefix.shape[0]
        q = self.fast_queries.expand(b, -1, -1) + self.fast_indicator(indicator)[:, None]
        h = q + self.fast_attn(q, self.fast_attn.project_kv(prefix), mask)
        logits = self.fast_out(h)
        target = self.tokenizer.encode(action_n.float())
        return F.cross_entropy(logits.flatten(0, 1).float(), target.flatten())

    def indicator_for(self, batch: dict[str, Tensor], b: int, device) -> Tensor:
        ind = batch.get("indicator")
        ind = torch.full((b,), POSITIVE, device=device, dtype=torch.long) if ind is None else ind.long()
        if self.training and self.config.indicator_dropout > 0:
            drop = torch.rand(b, device=device) < self.config.indicator_dropout
            ind = torch.where(drop, torch.full_like(ind, NULL), ind)
        return ind

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        c = self.config
        prefix, mask = self.encode(batch)
        b, device = prefix.shape[0], prefix.device
        hd = self.heads(prefix, mask)
        action_n = self.normalise(batch["action"].float())
        ind = self.indicator_for(batch, b, device)
        use_prior = torch.rand(b, device=device) >= (c.prior_dropout if self.training else 0.0)
        source = self.source(batch, hd, torch.randn_like(action_n), use_prior)
        eta = sample_eta(b, device)
        x = interpolate(action_n, source, eta)
        memory = prefix.detach() if c.knowledge_insulation else prefix
        v = self.expert(x, eta, self.condition(hd, ind), self.expert.cache(memory), mask)
        loss_flow = flow_loss(v.float(), action_n, source, eta, batch.get("action_valid"))
        logs = {"flow": float(loss_flow.detach())}
        loss = loss_flow
        if "target_pos" in batch:
            err = batch["target_pos"] - batch["eef_pos"] - hd["target_dpos"]
            weight = (2 * c.nll_beta * hd["log_sigma"].detach()).exp()
            nll = (weight * (0.5 * (err / hd["log_sigma"].exp()).pow(2) + hd["log_sigma"])).sum(-1).mean()
            r_t = batch["eef_rot"].transpose(-1, -2) @ rot6d_to_matrix(batch["target_rot6d"])
            geo = geodesic_angle(rot6d_to_matrix(hd["target_rot6d"]), r_t).mean()
            loss = loss + c.w_target * (nll + geo)
            logs |= {"target_nll": float(nll.detach()), "target_geo": float(geo.detach())}
        if "mode" in batch:
            ce = F.cross_entropy(hd["mode_logits"].float(), batch["mode"].long())
            loss = loss + c.w_mode * ce
            logs["mode"] = float(ce.detach())
        if c.fast_aux:
            lf = self.fast_loss(prefix, mask, ind, action_n)
            loss = loss + c.w_fast * lf
            logs["fast"] = float(lf.detach())
        logs["loss"] = float(loss.detach())
        return loss, logs

    @torch.no_grad()
    def sample(self, batch: dict[str, Tensor], steps: int | None = None, beta: float | None = None,
               indicator: int = POSITIVE, use_prior: bool = True, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        c = self.config
        prefix, mask = self.encode(batch)
        b, device = prefix.shape[0], prefix.device
        hd = self.heads(prefix, mask)
        noise = torch.randn(b, c.horizon, c.action_dim, device=device, generator=generator)
        source = self.source(batch, hd, noise, torch.full((b,), use_prior, device=device))
        kv = self.expert.cache(prefix)
        ind = torch.full((b,), indicator, device=device, dtype=torch.long)

        def velocity(x: Tensor, eta: Tensor, i: Tensor) -> Tensor:
            return self.expert(x, eta, self.condition(hd, i), kv, mask).float()

        x = euler_sample(velocity, source, steps or c.denoise_steps, ind, c.cfg_beta if beta is None else beta)
        return {"actions": self.denormalise(x), "target_dpos": hd["target_dpos"], "target_rot6d": hd["target_rot6d"],
                "sigma": hd["log_sigma"].exp(), "mode_probs": hd["mode_logits"].softmax(-1)}


__all__ = ["KVLA", "KVLAConfig"]
