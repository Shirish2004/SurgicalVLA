# Architecture: SurgicalVLA-K

![Fig. 1. SurgicalVLA-K](fig/surgicalvla_k.svg)

![Fig. 2. Learning from experience](fig/surgicalvla_k_recap.svg)

Interactive versions: `fig/surgicalvla_k.html`, `fig/surgicalvla_k_recap.html` (specs in the matching
`.json`). Dashed blocks in the figures are planned, not built. The design rationale and the ablation
matrix are in [`sota_plan.md`](sota_plan.md) §3; this file describes what the code in
`src/surgicalvla/kvla/` does now.

SurgicalVLA-K is our own VLA. It takes the flow-matching expert, knowledge insulation, discrete
auxiliary action tokens and advantage conditioning from π0/π0.5/π0.6, the small truncated VLM and
cached prefix from SmolVLA, chunked continuous actions from OpenVLA-OFT, and SE(3), minimum-jerk
priors and safety filters from classical robotics.

## 1. Components

| Part | File | What it does |
|---|---|---|
| Backbone | `backbone.py` | SmolVLM2-500M truncated to 16 of 32 layers, width 960, images at 512 px (64 tokens per view), state token, optional extra tokens. `vlm_mode` is `frozen`, `lora` (r32 on vision and text, default) or `full`. Trained weights are fp32 |
| Classical tokens | `classical.py` | per-view mask moments (presence, area, centroid, orientation, elongation, skew), specular mask, end-effector pose token; zero-initialised so they start as a no-op |
| Heads on the detached prefix | `model.py` | target pose T̂ (Δp, 6-D rotation) with uncertainty σ̂ (floor 0.005, β-NLL), 6 motion modes |
| Action-token head | `model.py`, `fast.py` | DCT of the chunk (8 coefficients × 10 dimensions, 255 levels), 80 parallel queries over the prefix, cross-entropy. Under knowledge insulation it is the only loss that trains the VLM |
| Action expert | `expert.py` | 6 blocks, width 512, 8 heads; self-attention over [indicator, target] condition tokens and the action tokens; cross-attention to the cached keys and values of the detached prefix; sinusoidal flow-time embedding |
| Kinematic-prior flow (KPFM) | `prior.py`, `flow.py` | the flow starts from x₀ = λμ + (1 − λ(1 − s))ω, where μ is a minimum-jerk SE(3) path to T̂ and λ = exp(−σ̂/tol) its confidence; prior dropout 0.2 trains the plain Gaussian source too |
| Sampling | `flow.py`, `model.py` | Euler integration (10 steps), classifier-free guidance over the advantage indicator (β = 1 by default) |
| Safety filter | `safety.py` | step clamp, workspace box, control-barrier keep-out sphere, orientation cone, RCM distance check; Schmitt gripper trigger with dwell; mode-based executed horizon |
| Learning from experience | `value.py`, `recap.py`, `indicators.py` | 201-bin distributional value model on time-to-completion returns, n-step advantages, per-task thresholds, interventions forced positive, 30% indicator dropout |
| Self-derived labels | `labels.py`, `data.py` | targets at the next gripper event or chunk end, modes from gripper events and speed, returns; no human labels |

Action per step: position delta (3), rotation delta as 6-D (6), gripper closure (1). Chunk length is
set per dataset (10 for SurgVLA at 1 Hz); 10 steps execute per plan.

## 2. Objective

```
L = w_fast · CE(action tokens)                         trains the VLM (and the token head)
  + e^(−η/2) · ‖v(x_η, η, I, sg(prefix)) − (a − x₀)‖²   flow matching from the KPFM source
  + w_target · (β-NLL(T̂, σ̂) + geodesic(R̂, R))           on sg(prefix)
  + w_mode · CE(mode)                                    on sg(prefix)
```

Defaults: `w_fast` 1.0, `w_target` 0.1, `w_mode` 0.05; η sampled toward noise (shifted Beta).

## 3. Planned, not built

Sub-task text prediction, progress and scorer heads, relation tokens, SurgicalSAM masks, residual RL
and consistency distillation. Each enters behind a flag with a matched ablation (`sota_plan.md` §4).

## 4. Legacy model

The earlier SmolVLA-MoE model (object tokens, auxiliary vision heads, latent reasoning, routed
expert) from the archived LIBERO phase is still in `src/surgicalvla/modules/` but is not maintained
or evaluated.
