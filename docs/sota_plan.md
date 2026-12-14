# SurgicalVLA-K: the model-first plan for a medical VLA (v3)

Status: **plan only (2026-12-14). No number in this document is a result.** Every number is either
a measured repo result (with its protocol), a *reported* external number this project has **not**
reproduced, or a hypothesis. `PAPER.md` and `results/claims.json` stay the only sources of truth for
claims.

What changed from v2 (same day):

1. **Order.** The novel VLA comes first (Part I). Benchmarks are the instrument that proves it
   (Part II). Our own benchmark (SAT-Bench, `docs/sat_bench_plan.md`) comes last, after the model has
   passed its external gates.
2. **Benchmarks must ship a simulator and a dataset** (or a demonstration generator). Real-robot-only
   results (SRT-H, RoboNurse-VLA, GR00T-H, SutureBot online) are context, never a comparison.
3. **Handover now has simulator benchmarks with published scores:** HandoverSim (human→robot, with
   GenH2R/MobileH2R results) and R2HandoverSim (robot→human, IROS 2026). They replace "SurgicAI only"
   as the handover evidence.
4. **Classical control, kinematics and classical vision enter the model as in-model priors**
   (Part I §3), following the lesson of SkilledVLA without its external skill library.
5. LIBERO, LIBERO-Plus and VLABench are dropped (2026-12-14), not even run as regression checks.
   The project evaluates on surgical benchmarks only (Part II).

Companions: `docs/sat_bench_plan.md` (own benchmark), `docs/kvla_training.md` (training method),
`docs/evaluation.md` (SurgVLA-Bench protocol), `NEXT.md` (gates), `dev.md` (measured history),
`evolution/ledger.md` (archived LIBERO phase: every arm and its kill reason).

---

## 0. Verdict in one page

1. **The contribution is a model, not a leaderboard entry.** The model is **SurgicalVLA-K**: a
   SmolVLA-derived flow-matching VLA whose action head starts from a *kinematic prior* (a
   minimum-jerk SE(3) trajectory toward a target the model predicts itself) instead of from Gaussian
   noise, with label-free target, mode and relation heads, and a classical safety filter on the
   output. One checkpoint, one config, no external planner or skill library.

2. **Why this design and not more heads.** Every capacity-style component tried on LIBERO (planner,
   latent CoT, MoE routing, language FiLM, termination controller, consensus decoding, event memory)
   was neutral or negative at matched budget (`evolution/ledger.md`). The only large replicated lever
   was the recipe (LoRA r32 on text+vision, +14.3 at 6k). The published surgical failures are
   *precision* (needle 8%), *disambiguation* (needle with distractors 10%) and *long-horizon
   placement* (hemostasis 2%). SkilledVLA shows that classical structure helps most "where tolerance
   is tightest" (53% → 74% in simulation, 5% → 60% on a real toss task). SurgicalVLA-K puts that
   structure inside the flow head instead of beside it.

3. **Where it is proved, in order:**
   - **SurgVLA-Bench** (SurRoL/PyBullet, 8 laparoscopic tasks, 800+ demos): primary. Published
     single-model best average **24.5** (OpenVLA); per-level bests **38.0 / 27.3 / 29.0**; hard cells
     needle **8**, needle + distractors **10**, hemostasis **2**.
   - **HandoverSim** (PyBullet, human→robot, 1,000 scenes from DexYCB): reported bests around
     **86%** (GenH2R, s0) and **41% / 68%** on the harder t0/t1 splits; *verify the exact table*.
   - **R2HandoverSim** (robot→human, UR5e to a MANO hand, IROS 2026): five handover-quality metrics,
     four published baselines; Intent-Handover best average, Contact-Handover best on S0; *numbers to
     be copied from Table I before use*.
   - **SurgicAI** (AMBF/ROS, explicit Handoff): BC **0.83**, hierarchical **0.60**. Conditional on
     install.
   - **SAT-Bench** (ours): after the above, as a first-reported-baseline benchmark.

4. **Gates before any SOTA wording:** oracle ≥90% on every SurgVLA task, a reproduced SmolVLA row,
   3 training seeds for the finalist, 50 trials/task under the published protocol, and a licence
   route for the SurgVLA data (none declared; S1).

5. **Budget.** Model build + SurgVLA claim ≈ 30 GPU-days on the single RTX A4500 (20 GiB, governed
   at 85%); handover benchmarks ≈ 10 more; SAT-Bench separately.

---

## Part I — The model

## 1. What the evidence says (repo + literature)

### 1.1 Measured in this repo (archived LIBERO-Spatial phase)

These runs predate the surgical scope. They are kept because they fixed the recipe and the execution
horizon the surgical model uses; no LIBERO run is planned.

| Model | Train | h10 | h50 | Protocol |
|---|---|---|---|---|
| SmolVLM2-500M, dense, frozen VLM | 6k | 73.0 / 77.3 | — | canonical, 2 seeds |
| + LoRA r32 text+vision | 6k | **87.3 / 84.3** | — | canonical, 2 seeds |
| SmolVLM2-2.2B, 12 layers | 6k | 80.7 / 86.7 | — | canonical, 2 seeds |
| Re-trained SmolVLA control | 30k | **86.9** | 73.9 | canonical, 3 seeds |
| Released SmolVLA | — | 85.1 | 64.5 | canonical, 3 seeds |
| full_25k + 3k FP32 (r25c, current SurgicalVLA reference) | 25k+3k | 86.3 | — | screen, 3 seeds |

Carry-overs: (a) LoRA r32 is the recipe; train with adapters from step 0, not as a continuation;
(b) execute 10 of 50 actions (horizon dominates: +13 to +18 points); (c) FP32 master weights;
(d) 2.2B costs 7× train time and 4× latency (p95 chunk 1.32 s) — escalation only; (e) the full
model's collapse at h10 was a re-grasp loop (643 of 1,000 failures) caused by stale conditioning —
any in-model state that conditions the expert must be refreshed on the executed horizon in training
too; (f) bundles hide attribution (`s_v3`: −3.3 with no culprit) — single-factor arms only.

### 1.2 What the VLA survey says (Sapkota et al., arXiv 2505.04769)

The survey's challenge list maps onto this project as follows (paraphrased):

| Survey challenge | Consequence for SurgicalVLA-K |
|---|---|
| Real-time inference (autoregressive decoding, large backbones) | Keep 0.5B + LoRA (mergeable), KV-cache the prefix across denoising, fewer flow steps via the kinematic prior (§3.4) |
| Multimodal action representation; discrete tokens lose precision in fine-grained or surgical tasks | Continuous flow head in SE(3); discrete only for the gripper |
| Safety assurance in open worlds; suggested runtime risk modules and constrained optimisation | Classical safety filter (CBF-style projection) on the executed chunk (§3.7) |
| Dataset bias, grounding, generalisation to unseen tasks | Relation-invariant object tokens; cross-level transfer probe; paraphrase probe |
| Robustness to lighting, occlusion, clutter | Specular-aware preprocessing, wrist stream, perturbation axes (ours, labelled) |
| Healthcare: RoboNurse-VLA handover as the reference application | Handover is a first-class target (HandoverSim, R2HandoverSim, SAT-Bench) |

### 1.3 What SkilledVLA teaches (arXiv 2611.41634)

SkilledVLA adds two per-arm heads to GR00T: a skill classifier (debounced over two calls) and a 9-D
target head (position + two rotation rows), trained with stop-gradient so only the flow loss reaches
the backbone. Skills (pick_up with SAM + antipodal grasps, cuRobo move_to, insertion with spiral
search, handoff, toss) run until completion. Gains were largest on tight-tolerance tasks (threading
42 → 82, coffee 20 → 54).

What we take: stop-gradient heads, a 9-D target, debounced mode switching, the observation that
precision benefits from analytic structure. What we do **not** take: human/VLM-annotated skill
labels (ours are self-derived), and an external hand-engineered skill library (out of scope under
the 2026-12-05 rule that every change lives inside the VLA and serves any task). The novelty gap
SkilledVLA leaves open: its targets parameterise *external* controllers; the flow policy itself never
uses them. SurgicalVLA-K feeds the target back into the flow as the *source of the transport*.

## 2. Design principles

1. Inside the model, benchmark-agnostic. A component is allowed if it reads only policy-visible
   inputs, is the same for every task and benchmark, and is a layer or a deterministic function in
   the sampler. Benchmark action-space adapters (7-D→5-D for SurRoL) are interfaces, not policy.
2. Classical where physics is known, learned where it is not. Rotations, interpolation, limits,
   hysteresis and safety envelopes are analytic. Target selection, timing and residual motion are
   learned.
3. Label-free. Targets, modes and relations come from demonstration events (gripper open/close,
   speed minima, contact), not from human labels. Simulator ground truth is used only to *validate*.
4. Every component is a config flag, default off, with one ablation arm and a kill rule.

## 3. SurgicalVLA-K architecture

### 3.0 Final architecture (v4, 2026-12-14): our own VLA, not a SmolVLA variant

![Fig. 1](fig/surgicalvla_k.svg)

![Fig. 2](fig/surgicalvla_k_recap.svg)

Interactive versions (shapes, parameters, step-through): `docs/fig/surgicalvla_k.html`, `docs/fig/surgicalvla_k_recap.html`; specs in the matching `.json`, rendered with the dl-paper-diagrams plugin.

User decision: the VLA need not inherit any fixed model. SurgicalVLA-K is our own design that takes
the best-evidenced principles from π0/π0.5/π0.6 (flow expert, knowledge insulation, FAST auxiliary
tokens, sub-task prediction, RECAP advantage conditioning), SmolVLA (small VLM, layer truncation,
KV-cached prefix), OpenVLA-OFT (chunked continuous actions), SkilledVLA (target head, debounced modes)
and classical robotics (SE(3), minimum-jerk priors, safety filters). The SmolVLM2 backbone is a
default behind an interface, swappable for any commercial-licence VLM with a matched comparison.

```
                ┌──────────────────────── VLM backbone (LoRA r32, truncated) ───────────────────────┐
 images ───────►│ SigLIP ─► pixel-shuffle ─► tokens                                                  │
 classical ────►│ object / relation / principal-axis / specular / eef / hand tokens (zero-init)     │
 language ─────►│ prompt  ─► [sub-task text ℓ̂ (AR CE)] ─► [Advantage: pos | neg | ∅] ─► FAST tokens (AR CE) │
 proprio ──────►│ state token                                                                         │
                └──────────┬──────────────────────────────────────────────────────────────────────────┘
                           │ stop-gradient (knowledge insulation): expert reads sg(prefix KV)
            heads (sg) ────┼─► mode (6) · target T̂ (9-D + log σ) · progress · scorer
                           │
                ┌──────────▼───────────── action expert (own weights, flow matching) ─────────────┐
                │ x₀ ~ N(μ_minjerk(eef → T̂), Σ(σ̂))   (KPFM)   or N(0, I) (prior dropout)            │
                │ cross-attn to sg(prefix) + indicator token + target token → velocity field        │
                │ chunk H=50 at the robot rate: Δp (3) + Δr 6-D (6) per arm, grip/hand closure       │
                │ inference: CFG over indicator (β=1 default, ≤2.5), 2–10 Euler steps, KV cache      │
                └──────────┬──────────────────────────────────────────────────────────────────────┘
                           ▼
        Schmitt gripper + dwell ─► safety filter (limits, cone, RCM, CBF keep-out, release gate)
                           ▼
        executed horizon from mode (5–20) ─► [optional residual RL policy for micro-corrections]

 value model (separate, smaller backbone): p_φ(V | o, ℓ) over 201 bins of normalised steps-to-success
```

Training objective (factored likelihood; the continuous term is the flow-matching surrogate):

```
L = CE(ℓ̂ | o, ℓ)                                    sub-task text (label-free: mode name + target class)
  + CE(FAST(a) | I, o, ℓ̂)                           discrete auxiliary actions; trains the VLM (KI)
  + w(η) · ‖ v_θ(x_η, η, I, sg(prefix)) − (a − x₀) ‖²   flow / KPFM; gradients stop at the prefix
  + heads (target NLL + geodesic, mode CE, progress BCE, scorer CE), all on sg(prefix)
```
with x_η = η a + (1−η) x₀, η ~ Beta-shifted toward noise, w(η) = e^{−η/2}, indicator I dropped
30% of the time (I = ∅).

**Learning from experience (RECAP-style, §3.11)** follows the π0.6* recipe: distributional value
function on time-to-completion reward, binarised advantage indicator with per-task threshold ε_ℓ,
CFG at inference, interventions forced to I = True, each iteration re-fine-tuned from the pre-trained
anchor. Simulation (SurgVLA-Bench, WardZero/i4h) replaces the robot fleet; teleoperated interventions
come from the Piper rig and WardZero's webcam teleop.


### 3.1 Overview

```
 main img ─┐                                   ┌─► mode head (sg)    ─► reach/grasp/transport/align/release/hold
 wrist img ┤ SigLIP (LoRA r32) ─┐               ├─► target head (sg)  ─► 9-D target T̂ + log-variance
 instr ────┤                    ├─ VLM prefix ──┼─► scorer (sg)       ─► which candidate object
 state ────┘                    │   (KV cache)  └─► progress (sg)     ─► stall / replan
                                │
 classical vision tokens ───────┤  (mask moments, principal axis, specular mask, eef image point)
 relation tokens (pairwise) ────┘
                                         T̂, σ̂ ─► kinematic prior μ = minjerk_SE3(eef → T̂), Σ = f(σ̂)
                                                          │
 action expert (flow matching) : x₀ ~ N(μ, Σ)  ──►  x₁ = SE(3) chunk (Δp 3, Δr 6-D, grip logit)
                                                          │
                                  gripper Schmitt trigger ─► safety filter (CBF / limits / RCM / cone)
                                                          ─► executed horizon 5–20 (from mode)
```

### 3.2 Backbone and recipe (lock first; Phase M1)

| Choice | Value | Evidence / rule |
|---|---|---|
| VLM | SmolVLM2-500M-Video-Instruct, 16 layers, Apache-2.0 | best measured result per cost; 32 layers no gain |
| Adaptation | LoRA r32/α32 on text + SigLIP, FP32 master weights, BF16 compute | +14.3 at 6k |
| Action head | flow matching, chunk 50, execute 10 (later: from mode head) | horizon gain |
| EMA | 0.999 | untested; arm |
| Batch | 32 effective (micro 8 × 4) | fits 20 GiB under the governor |
| Escalation | SmolVLM2-2.2B (Apache-2.0) only if 0.5B cannot pass Gate M3 on Level 1 | 7× cost, latency flag |
| Other backbones | any commercial-licence VLM with a matched-budget comparison (CLAUDE.md §3); verify each licence (several 3B-class VLMs are research-only) | user decision 2026-12-04 |

Recipe arms before architecture: L1-regression head vs flow (OpenVLA-OFT style), EMA, LoRA rank
16/64. If L1 wins by ≥3 points on SurgVLA Level 1 (2 seeds), everything is re-based on it and §3.4
becomes "prior-anchored L1" (the residual formulation still holds).

### 3.3 Perception: learned tokens plus classical vision (label-free)

**Segmenter: SurgicalSAM, not SAM3 (user decision, 2026-12-14).** SurgicalSAM (Yue et al., AAAI
2024, arXiv 2308.08746, `github.com/wenxi-yue/SurgicalSAM`) keeps the SAM ViT-H image encoder frozen
and trains only a lightweight *prototype-based class prompt encoder* with contrastive prototype
learning, so a class id (not a point or box) prompts a mask. It was trained on EndoVis2017/2018 with
seven da Vinci instrument classes (bipolar forceps, prograsp forceps, large needle driver, monopolar
curved scissors, ultrasound probe, suction, clip applier; 2017 adds vessel sealer and grasping
retractor). How it enters SurgicalVLA-K:

| Issue | Consequence | Plan |
|---|---|---|
| Classes are real EndoVis instruments | the SurRoL PSM tool and SAT-Bench tray instruments map onto them; gauze, needle, bleeding spot, vessel mark, kidney/spleen do **not** | add new class prototypes for the benchmark objects (below); keep the EndoVis prototypes for instruments |
| Training a prototype needs masks | the project is label-free | **self-derived masks:** (a) grasp-event motion masks — after the first gripper close, pixels that move rigidly with the end effector belong to the grasped object (frame differencing + SAM mask refinement from the motion centroid as a point prompt); (b) contact-event masks for targets (spot/vessel) from the region the tool tip touches at the keyframe. Simulator segmentation is used only to *validate* mask IoU |
| Domain gap (rendered SurRoL vs endoscopic video) | zero-shot instrument masks may be poor | measure zero-shot IoU on 200 rendered frames against simulator masks (validation only); if < 0.5, fine-tune the prompt encoder on self-derived masks only, encoder stays frozen |
| ViT-H encoder cost (~0.6 B params) | per-step use breaks latency | run the encoder once per executed chunk (every 5–20 steps), reuse masks with optical-flow warping in between; measure p95; test SAM-family smaller encoders only with re-trained prototypes |
| Released checkpoints declare no licence; EndoVis data has challenge terms (verify) | cannot ship their weights under the commercial-use rule (CLAUDE.md §3) | code is MIT: vendor the prompt encoder into `src/surgicalvla/third_party/surgicalsam/` with its LICENSE; use released weights for research screens only; train our own prototypes on licence-clear data for anything released |
| Repo pins Python 3.8 / PyTorch 1.11 | conflicts with the pixi env | port the module (small), not the environment; numerical parity test against the released inference on 20 frames |
| Class-promptable only | an unknown object has no prototype | the scorer (§3.3) chooses among prompted classes; out-of-vocabulary objects fall back to grid tokens with a validity bit |

The swap is a departure from the reference perception and needs the matched ablation (arm K11).

**Learned (existing, extended):** K = 6 object candidates + end effector from frozen SurgicalSAM masks and
mask-pooled DINOv2 features; pairwise relation block (Δposition in the eef frame, distance,
direction, relative depth and size, coarse above/below/left/right signs) through a zero-initialised
MLP; canonical ordering + slot-shuffle augmentation so slot identity carries no information
(permutation probe target ≈0; currently −6.3 on LIBERO).

**Classical, computed per frame, deterministic, no training:**

| Token | Method | Why |
|---|---|---|
| Principal axis per mask | second-order image moments (PCA of mask pixels) → axis angle, elongation, centroid | needle and instrument orientation; the published needle failure is a rotation failure |
| Tip/handle polarity | skeleton endpoints + width profile along the principal axis | handle-first presentation in handover; blade direction for safety |
| Specular mask | HSV saturation/value thresholds, dilated; masked out of mask pooling | metal instruments and wet tissue saturate SigLIP/DINOv2 features |
| End-effector image point | forward kinematics + camera intrinsics/extrinsics when the simulator exposes them; otherwise the SurgicalSAM instrument-mask tip (EndoVis instrument prototypes) | gives the expert an explicit "where am I in the image" anchor |
| Stereo/two-view depth | triangulation of matched mask centroids between main and wrist views when calibrated; monocular depth otherwise | SurgVLA has no depth at eval |
| Hand state (handover) | MediaPipe-style hand landmarks or a hand mask (SurgicalSAM has no hand class; use a dedicated hand segmenter) + palm normal from mask moments; constant-velocity Kalman filter | predicts where the receiving hand will be at contact time |

Each token goes through its own zero-initialised projection (the model starts identical to the
control). The classical extractors are fixed functions of the image, so they are "inside the model"
in the same sense as the frozen vision tower.

**Target scorer:** cross-attention from instruction tokens to candidate tokens → softmax over K,
supervised by the grasp-event pseudo-label (the candidate nearest the eef at the first gripper
close). Validation only against simulator state.

### 3.4 Kinematic-prior flow matching (KPFM) — the core contribution

Standard flow matching transports x₀ ~ N(0, I) to the demonstrated chunk x₁. KPFM transports from a
**prior centred on an analytic trajectory**:

- Target head predicts T̂ = (p̂, R̂) relative to the current eef pose and a log-variance σ̂ (Gaussian
  NLL on position, geodesic + learned scale on rotation). Supervision: the eef pose at the next
  demonstration keyframe (first gripper close, first release, or contact event), label-free.
- Prior mean μ: a **minimum-jerk** interpolation in position and **SLERP with a minimum-jerk time
  scaling** in rotation from the current eef pose to T̂, sampled at the chunk's 50 steps, clipped to
  the observed per-step speed envelope of the training data; gripper channel of μ from the mode
  head (closed during transport, open during reach).
- Prior covariance Σ = diag(s(σ̂)): when the target head is uncertain, Σ grows and KPFM reduces to
  ordinary flow matching. When σ̂ is large or the mode is "hold", μ is the current pose.
- Train: x₀ = μ_GT + Σ^½ ε with T from the keyframe plus noise and 10–20% dropout to N(0, I)
  (scheduled sampling; replaced by T̂ for 30% of samples late in training). Loss: the usual flow
  velocity loss on the straight path x₀ → x₁.
- Test: integrate from x₀ = μ(T̂) + Σ^½ ε. Hypothesis: the transport is shorter, so 2–4 Euler steps
  match 10 (latency), and precision near the target improves because the coarse path is analytic.

Prior art to cite and separate from (verify each before citing): BRIDGeR (interpolant-based
diffusion from an informative source), residual policy learning, and SkilledVLA (targets for
external controllers). The claimed difference: the source is built *inside the policy* from its own
label-free target prediction and uncertainty, in SE(3), at every chunk.

Kill rule: KPFM vs plain TCFM-as-token (target appended as a token, Gaussian source) at matched
budget; if KPFM is not ≥2 points better on T1-2/T2-3/T3-2 or does not cut flow steps at equal
success, the contribution reverts to "target token" and the paper says so.

### 3.5 Action parameterisation and gripper

- **SE(3) chunk:** Δposition (3) + Δrotation 6-D (6) per step; integrate on SO(3) with the existing
  `rotation_6d_to_matrix` / geodesic utilities; loss L1 position + geodesic rotation.
- **Gripper:** one logit per step, BCE; at execution a Schmitt trigger (two thresholds) with a
  minimum dwell of 6 steps. Targets SmolVLA's T1-1 = 0 (reaches the gauze, never closes).
- **Benchmark adapters** stay outside the model: SurRoL 7-D→5-D (`src/surgicalvla/evaluation/surgvla.py`,
  12 tests), HandoverSim/R2HandoverSim eef-delta → Panda/UR5e via the simulator's IK.

### 3.6 Mode head and execution schedule (label-free, stop-gradient)

Six modes `reach, grasp, transport, align, release, hold`, pseudo-labelled once from gripper events,
eef speed minima and orientation-change peaks (`pseudolabels/phases.py`). Uses, in the sampler only:

- debounced boundary replanning (two consecutive chunks agree before a switch, as in SkilledVLA);
- executed horizon per mode from the training split's median phase duration, clipped to [5, 20];
- `hold` triggers a short wait-in-place (used in handover until the receiver's hand is in reach);
- progress head (scalar, demonstration time fraction) triggers a replan after N stalled chunks.

Anything fed back into the expert (mode token, target) is refreshed on the executed horizon during
training as well — the lesson of the planner-memory collapse.

### 3.7 Classical safety and kinematic constraints (output filter)

Applied to the integrated chunk before execution; deterministic, logged, ablated:

| Constraint | Method | Where it matters |
|---|---|---|
| Workspace and joint/velocity limits | box projection + per-step rate limit | all |
| Orientation cone | existing `boundary.py`, fitted on training episodes only | instrument presentation, needle |
| Remote centre of motion (laparoscopic) | project the tool axis through the port point (when the embodiment declares one) | SurRoL PSM |
| Human keep-out / approach speed | discrete-time control barrier function: minimal-norm correction keeping h(x) = d(eef, hand) − d_min ≥ 0 with decay γ; speed scaled by distance | handover |
| Release gate | open the gripper only when the receiver's hand state says "closed on handle" (or the benchmark's equivalent signal) | robot→human handover |

The filter is reported as a constraint with violation counts, never as a success claim. Its cost
in success is an ablation row.

### 3.8 Training and learning paradigm

1. SFT with the losses below, LoRA r32, FP32 master, 6k screens / 12k arms / 30k finalist.
2. Optional surgical/handover pretraining (Part II §6) for one ablation: does Open-H or GenH2R
   synthetic data improve the downstream benchmark at matched fine-tuning budget?
3. RL fine-tuning in simulation with the existing ReinFlow-GRPO code (`src/surgicalvla/rl/`) on the
   binary success reward, only after the SFT finalist exists; seeds disjoint from evaluation seeds.

```
L = L_flow(SE(3) chunk | KPFM source)
  + w_tgt  · [NLL(p̂, σ̂) + geodesic(R̂)]   (sg prefix)
  + w_mode · CE(mode)                       (sg prefix)
  + w_sc   · CE(candidate)                  (sg candidates)
  + w_prog · BCE(progress)                  (sg prefix)
  + w_grip · BCE(gripper)
```
Starting weights 0.2 / 0.1 / 0.1 / 0.05 / 1.0, ramped over 2k steps.

### 3.9 Config surface (all default off)

```yaml
smolvla_moe:
  relation_tokens: true
  obj_candidates: 6
  obj_order_invariant: true
  classical_tokens: [principal_axis, polarity, specular_mask, eef_point]
  segmenter: "surgicalsam"       # surgicalsam | sam3 (reference ablation, K11)
  segment_every: "chunk"         # chunk | step
  hand_tokens: false            # handover benchmarks
  target_scorer: true
  target_head: true
  target_uncertainty: true
  flow_source: "kinematic"      # gaussian | token | kinematic   (KPFM when kinematic)
  prior_dropout: 0.15
  flow_steps: 10                # arm: 2, 4
  action_frame: "se3"
  gripper_head: true
  gripper_schmitt: [0.35, 0.65]
  gripper_dwell: 6
  mode_head: true
  mode_replan: true
  adaptive_horizon: true
  safety_filter: [limits, cone]  # + rcm, cbf_human, release_gate
  action_head: "flow"            # flow | l1
  wrist_stream: "main"           # main (published SurgVLA protocol) | real
```

### 3.11 Learning from experience: three-stage pipeline

| Stage | Data | Objective | Output |
|---|---|---|---|
| 1. Offline-RL pre-training | all demos + all recorded rollouts (successes and failures) across tasks | value model (201-bin CE on normalised returns, per-task max length); policy with indicator I = [A > ε_ℓ], ε_ℓ at the 30th percentile per task, 30% indicator dropout | π_pre, V_pre |
| 2. Precision SFT warm start | curated demos of the target task, I = True | same loss, LoRA, KPFM on | π⁰_ℓ |
| 3. Iterated rollouts + interventions | autonomous rollouts (sim; real Piper when available) + HG-DAgger interventions, I forced True on corrections | re-train V and π **from the anchors V_pre, π_pre** on the cumulative buffer; N-step advantages (N = one chunk, 50 steps) in post-training, Monte-Carlo in pre-training | π^k_ℓ |

Reward: r_t = −1 per step, 0 at a successful end, −C_fail at a failed end; returns normalised to
(−1, 0) per task. Threshold, not CFG weight, controls aggressiveness: β = 1 by default, β ∈ [1.5, 2.5]
only as an ablation; ε_ℓ at the top 30% (pre-training), 40% (fine-tuning), 10% (filtering slow runs).

Extensions, each an arm: **residual RL** (frozen VLA after stage 2; a small state-based policy outputs
bounded Δ-corrections at the control rate for insertion-type tasks such as T-07 and needle tasks);
**consistency distillation** of the flow head to 1–2 steps (ConRFT-style) if latency limits
reactivity; **ReinFlow-GRPO** (existing code) as the on-policy comparison.

Why this fits precision: the 201-bin critic keeps the value cliff at sub-millimetre misalignment
sharp; the indicator uses failed rollouts instead of discarding them; KPFM and SE(3) keep the
continuous head near an analytic path; the safety filter bounds what CFG can push.

### 3.10 Closed (do not rebuild)

Planner v2/v3, latent CoT as a contribution, MoE routing as a contribution, language FiLM,
termination head as a controller, consensus decoding, event-keyed memory, augmentation as a
continuation, language hinge on clean Spatial, 32-layer VLM, 2.2B as default. Also closed as a
strategy: external skill library, VLM checker at test time, benchmark-specific controllers.

## 4. Novelty claims and the ablation matrix

Claims, each with the arm that can kill it:

1. **KPFM** — a VLA whose flow source is a kinematic prior built from its own label-free target
   prediction and uncertainty. Proof: K3 vs K2 (source on/off at fixed target head), on precision
   cells and flow-step count.
2. **Classical-vision tokens for slender, specular instruments** — principal axis, polarity,
   specular masking. Proof: K5 vs K0 on needle cells and rotation error; zeroing probe.
3. **Relation-invariant grounding with a grasp-derived scorer.** Proof: K1 vs K0 on T2-1/T2-2,
   permutation probe ≈0, language-swap probe.
4. **In-model safety filter for human-in-the-loop handover** — CBF keep-out + release gate with
   measured violation rates at no significant success cost. Proof: K8 on R2HandoverSim / HandoverSim.

Arms (12k steps, 2 seeds, 50 trials/task as published; top two → 30k × 3 seeds):

| Arm | Change | Benchmark / metric | Kill rule |
|---|---|---|---|
| K0 | recipe control (per-level LoRA r32) | SurgVLA L1/L2/L3 | — |
| K1 | + relation tokens + scorer | T2-1/T2-2; permutation probe | < +5 or probe > 2 |
| K2 | + target head, target as token (Gaussian source) | T1-2/T2-3/T3-2 | < +2 or no precision gain |
| K3 | K2 with KPFM source | same + flow steps 2/4/10 | < +2 over K2 and no step saving |
| K4 | + SE(3) chunk + gripper Schmitt/dwell | T1-1/T1-2 success, chatter | < +2 on T1-2, chatter not halved |
| K5 | + classical-vision tokens | needle cells, rotation error | < +3 on T1-2 ∪ T2-2 |
| K6 | + mode head, replan, adaptive horizon | T3-1/T3-2, re-grasp rate | re-grasp down < 20% |
| K7 | + Open-H / GenH2R pretraining (matched fine-tune) | target benchmark | < +3 |
| K8 | + safety filter (CBF, release gate) | handover violations; success | success drop > 2 SE |
| K9 | L1 head instead of flow | all | < +3 → keep flow |
| K10 | ReinFlow-GRPO on the finalist | SurgVLA, HandoverSim | < +3 |
| K11 | segmenter SurgicalSAM vs SAM3 (reference), same tokens | mask IoU (validation), T1-2/T2-1/T2-2 | SurgicalSAM kept unless < SAM3 by > 2 SE; report latency |

Single-factor arms only. K3 is measured against K2, not K0.

---

## Part II — Benchmarks with simulators and datasets

## 5. Benchmarks and the state of the art to beat

All external numbers are **reported, not reproduced**. "verify" = copy the exact table from the
paper before it is used anywhere.

### 5.1 SurgVLA-Bench (primary) — arXiv 2606.29247, MICCAI 2026

SurRoL/PyBullet; PSM + ECM cameras; 8 tasks in 3 levels; dataset on HF (`Kanden1112/surg-vla-dataset`,
11.6 GB, RLDS + LeRobot); code `github.com/VCL-HNU/SurgVLA`. Protocol: LoRA per level, 50 trials per
task, 100 steps (L1–L2) / 150 (L3), 224×224 main image (the released SmolVLA script passes the main
image as the wrist image), 7-D state, 7-D action converted to 5-D. Licence: **none declared**.

| Model | T1-1 Gauze | T1-2 Needle | T1-3 Electro | T2-1 Gauze+D | T2-2 Needle+D | T2-3 Clip | T3-1 Pick-place | T3-2 Hemostasis | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenVLA | 36 | 2 | 76 | 8 | 2 | 72 | 0 | 0 | **24.5** |
| π0 | 76 | 0 | 0 | 0 | 4 | 6 | 56 | 2 | 18.0 |
| π0.5 | 78 | 8 | 0 | 36 | 10 | 14 | 12 | 0 | 19.75 |
| SmolVLA | 0 | 8 | 0 | 0 | 0 | 10 | 0 | 0 | 2.25 |

SOTA to beat: **24.5** average (OpenVLA); **38.0** L1 (OpenVLA), **27.3** L2 (OpenVLA), **29.0** L3
(π0); hard cells **8 / 10 / 2**. No later paper reporting SurgVLA-Bench numbers was found on
2026-12-14 (Surgical WAM, arXiv 2608.11204, reports dVRK PegTransfer, not this benchmark).

Targets (hypotheses): reproduce SmolVLA row; L1 > 38, L2 > 27.3, L3 > 29, average > 24.5 with 3
seeds; stretch L1 ≥ 50, needle ≥ 25, hemostasis ≥ 15.

### 5.2 HandoverSim (human → robot) — arXiv 2205.09747, ICRA 2022

PyBullet; Franka Panda; 1,000 scenes of 10 subjects handing 20 YCB objects (DexYCB motion);
splits s0–s3; success = object grasped from the hand and moved to a goal without hand contact,
drop or timeout. Extended by GenH2R (CVPR 2024, arXiv 2401.00929) with t0/t1 splits and large
synthetic scene sets, and MobileH2R (arXiv 2501.04595) for mobile bases.

| Method | s0 sequential | s0 simultaneous | t0 | t1 | Source |
|---|---:|---:|---:|---:|---|
| OMG planner | 62.50 (s0) | — | — | — | HandoverSim |
| GA-DDPG | 50.00 (s0) | — | — | — | HandoverSim |
| HandoverSim2real | 75.23 | 68.75 | 29.17 | 52.4 | GenH2R page (*verify column labels*) |
| **GenH2R** | **86.57** | **85.65** | **41.43** | **68.33** | GenH2R page (*verify*) |

Why it fits: dynamic receiver/giver hand, sterile-instrument-like rigid objects, a precision grasp
from a moving hand. Caveats: published methods use point clouds; our VLA uses RGB (+ optional depth)
and language — label the observation track. DexYCB and MANO licences are **non-commercial research**
(verify): fine for evaluation, a constraint for anything released.

### 5.3 R2HandoverSim (robot → human) — arXiv 2606.21011, IROS 2026

Robot→human handover of objects from a UR5e to a static MANO hand; five metrics (planning
feasibility, reachability, grasp stability, grasp affordance, safety) validated against a 30-person
user study; four published baselines; Intent-Handover best on average, Contact-Handover best on S0
(*copy Table I*). This is the closest simulator analogue of **instrument handover to a surgeon**.

Fit with the model: the benchmark scores the shared grasp/handover pose. The target head (§3.4)
predicts exactly that pose; the full closed-loop policy is then executed and scored with the same
five metrics plus our blade-direction and release-gate metrics (labelled "our protocol").

### 5.4 SurgicAI (secondary, conditional) — arXiv 2406.13865, MIT

AMBF + ROS Noetic; five low-level tasks including **Handoff**; BC 0.83, TD3+HER+BC 0.98 (RL + state,
not matched), hierarchical 0.60, R3M front/back 0.80/0.98. Target: beat BC 0.83 end-to-end with
images. Time-box the install to 2 days.

### 5.5 ORBIT-Surgical (stretch) — arXiv 2404.16027

Isaac Sim; needle handover single BC 0%, staged BC 40% (10 trials); primarily state-based. Run only if
Isaac fits the GPU after SAT-Bench Gate B0 (shared spike).

### 5.6 Dropped benchmarks

LIBERO, LIBERO-Plus and VLABench were dropped on 2026-12-14. They are not run, as headline or as
regression checks; the archived results stay in `evolution/` and §1.1.

### 5.7 Context only (real robot or different protocol)

SRT-H (100% ex vivo cholecystectomy steps), RoboNurse-VLA (100% static / 95% dynamic handover),
a 2026 voice-interactive scrub-technician study (forceps 85%, needle driver 80%, needle+suture 50%),
GR00T-H (25% end-to-end suturing), SutureBot ACT/π0. Cite; never tabulate against simulator numbers.

## 6. Datasets for training

| Dataset | Content | Size | Licence (verify) | Use |
|---|---|---|---|---|
| SurgVLA-Bench | 8 SurRoL tasks, RLDS/LeRobot | 800+ eps, ~40k frames, 11.6 GB | none declared | primary SFT (after S1) |
| SurRoL task code | regenerate demos with scripted oracles | unlimited | MIT | licence fallback, extra demos |
| GenH2R synthetic scenes + demos | procedurally generated H2R handovers | very large (stream, never materialise) | check repo | handover pretraining (K7) |
| HandoverSim / DexYCB | human handover motions | 1,000 scenes | non-commercial (verify) | eval; demo generation via OMG/GenH2R experts |
| R2HandoverSim | R2H scenes + baselines | — | check repo | eval; demo generation with our scripted expert |
| DexH2R | real H2R dexterous handovers, 4,282 trials | — | verify | offline only |
| Open-H-Embodiment | 780 h surgical robot data, 20 platforms | 4.5 TB | CC-BY-4.0 | optional pretraining (K7), offline metrics |
| SutureBot | 1,890 dVRK demos | — | CC-BY-4.0 | offline precision metrics |
| SAT-Bench (ours) | scripted + teleop demos | per `sat_bench_plan.md` | ours | after Part II gates |
| WardZero `lerobot_scrub` | scripted G1 scrub-nurse handover in MuJoCo (head RGB, 29-D state, 32-D action) | 60 eps, 8,626 frames | Apache-2.0 (WardZero) | SAT-Bench pipeline tests; pilot handover fine-tune |

Rules: licence and schema written into `docs/evaluation.md` (§ Datasets) before a dataset enters training; stream
from the Hub; no cross-embodiment mixing without an adapter; checksum every training shard.

## 7. Caveats and the fix for each

| ID | Caveat | Fix |
|---|---|---|
| S1 | SurgVLA code/data have no licence | written permission (`docs/surgvla_permission_request.md`); MIT SurRoL regeneration in parallel; no weight release until closed |
| S2 | no published row reproduced | oracle ≥90% on all 8 tasks, then SmolVLA per-level reproduction |
| S3 | 50 trials ≈ ±14 points at p≈0.5 | paired trials, Wilson + McNemar, 12-point paired rule or 3-seed sign |
| S4 | per-level vs all-task | two labelled tracks; only `per_level` compares to the paper |
| S5 | 800 demos | LoRA only, conservative augmentation, SurRoL regeneration for more demos (labelled) |
| S6 | frozen perception tuned for tabletop | specular masking, wrist stream, confidence-gated fallback to grid tokens |
| S7 | 7-D→5-D adapter | single tested adapter for every arm and baseline |
| S8 | one 20 GiB GPU, not 4×A6000 | staged gates; one job at a time; governor; GC |
| S9 | low ceiling | report absolute points + paired interval, never ratios only |
| S10 | no dVRK, no real surgical hardware | no sim-to-real language for surgical tasks; Piper handover pairing only in SAT-Bench |
| S11 | published table has one seed | 3 seeds for us; state theirs |
| S12 | wrist image = main image in the released script | reproduce that first; real wrist as a labelled ablation |
| S13 | normalisation/ordering errors | adapter round-trip test against recorded trajectories |
| S14 | per-task predicates | released predicates unchanged |
| S15 | handover benchmarks use point clouds / grasp-pose scoring | label observation track; score the target head and the closed-loop policy separately |
| S16 | MANO/DexYCB non-commercial | research evaluation only; SAT-Bench uses its own hand proxy |
| S17 | KPFM can lock onto a wrong target | uncertainty-scaled Σ, prior dropout, scorer confidence gate, target-jump hold |
| S18 | classical tokens can fail silently (bad masks) | each token carries a validity bit; zeroing probe; report mask failure rate |
| S19 | SurgicalSAM is trained on real EndoVis instruments; checkpoints unlicensed; ViT-H is slow | self-derived prototypes for new classes; own weights for release; chunk-rate segmentation (§3.3) |

## 8. Protocol and statistics

- **Tracks:** `per_level` (headline, comparable) and `all_tasks` (ours only) on SurgVLA; observation
  track (`rgb`, `rgbd`, `pcd`) on handover benchmarks.
- 50 trials/task (SurgVLA), the published split sizes on HandoverSim/R2HandoverSim; common initial
  states across arms; trial seeds in the run manifest.
- Wilson 95% intervals; paired McNemar; paired bootstrap for differences; 3 training seeds for
  defaults, 2 for arms; 100 trials for any cell below 5%.
- Report always: track, steps, seeds, simulator commit, adapter version, wrist setting, flow steps,
  latency mean/p95, safety-filter violations, reported vs reproduced.
- Probes: language use (correct/blank/wrong instruction), permutation, zeroing (target, classical
  tokens, relations), cross-level transfer L1→L2, paraphrase, perturbation axes (ours, labelled).
- GPU governor active in every train/eval loop; storage budget and GC after every analysis.

## 9. Phases, budget and gates (model first)

Measured costs: SmolVLA 500M LoRA 2.9 s/step and inference 68 ms mean / 430 ms p95 (earlier LIBERO
inputs); SurgicalVLA-K on SurgVLA level 2-1 about 2.7 s/step (batch 8 × 4) at 12 GB.

| Phase | Content | GPU-days | Gate |
|---|---|---|---|
| **M0 validity** | SurRoL + SurgVLA eval env (OSMesa); oracle on 8 tasks; dataset audit; SmolVLA per-level reproduction (6k LoRA, seed 0); language-use probe | 4 | **G-M0**: oracle ≥90% everywhere; SmolVLA avg within 6 points of 2.25 with T1-2/T2-3 non-zero; `analysis/reports/gate_m0.md` |
| **M1 recipe** | per-level K0 at 12k; L1 vs flow; EMA; LoRA rank | 6 | **G-M1**: recipe frozen (winner ≥3 points over K0 with 3 seeds, else K0) |
| **M2 build** | implement §3 modules behind flags; unit tests (SE(3) round-trip, permutation invariance, Schmitt dwell, stop-grad, KPFM source shapes and reduction to Gaussian when σ̂→∞, CBF projection minimality); smoke on L1 | 2 | all tests pass; smoke within 2 SE of K0 with flags off |
| **M3 arms** | K1–K6 single-factor on the owning level | 10 | **G-M3**: at least two of K1/K3/K5 pass their kill rule |
| **M4 claim (SurgVLA)** | finalist 30k × 3 seeds, all levels, both tracks, probes, latency | 8 | **G-M4**: beat 38.0 / 27.3 / 29.0 or 24.5 with paired interval above zero |
| **M5 handover** | HandoverSim harness + demo generation; R2HandoverSim harness; K7, K8 | 8 | **G-M5**: above HandoverSim2real on s0 and a top-two R2HandoverSim average under a labelled track |
| **M6 RL** | ReinFlow-GRPO on finalist (K10) | 4 | ≥ +3 on the target benchmark |
| **M7 SAT-Bench** | per `docs/sat_bench_plan.md` | separate | — |

Optional: SurgicAI (5 d) between M4 and M5; ORBIT-Surgical after SAT-Bench B0.

Kill/promote: success only (never val loss); a tie within 2 SE is a tie; re-open a kill within 2 SE
once at 100 trials; a head that changes no test-time behaviour is a diagnostic.

## 10. Claim tiers

| Tier | Wording | Precondition |
|---|---|---|
| 0 | harness valid | G-M0 |
| A | reproduces the SmolVLA row | G-M0, 3 seeds |
| B | improves on SmolVLA by X on Y | matched `per_level`, paired interval > 0 |
| C | competitive with published models | beats ≥1 published per-level best, 3 seeds |
| D | state of the art on SurgVLA-Bench | beats the best published single-model average or every per-level best, 3 seeds, reproduced positive baseline |
| H | best reported on HandoverSim / R2HandoverSim (observation track stated) | above the published best on the stated split, 3 seeds |

## 11. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| SurgVLA licence blocks release | high | permission + SurRoL regeneration |
| Harness mismatch | high | oracle + reproduction before any arm |
| KPFM gives no gain over a target token | medium | K2/K3 split keeps the target-head result publishable either way |
| Classical tokens brittle on rendered surgical scenes | medium | validity bits, zeroing probe, specular masking ablation |
| Handover benchmarks are point-cloud/grasp-pose oriented | medium | observation tracks; score head and policy separately |
| 50-trial noise | high | paired statistics, 3 seeds, 100 trials for small cells |
| Compute | high | staged gates, one job, governor, GC |
| Own-benchmark bias (SAT-Bench) | medium | external benchmarks first; equal baseline budgets |

## 12. Decisions that stay with the author

1. Licence route for SurgVLA data (permission vs SurRoL regeneration).
2. Is an *in-model* classical prior (KPFM, safety filter) inside the 2026-12-05 rule? This plan
   assumes yes (deterministic, task-agnostic layers); an external SkilledVLA-style skill library stays
   out unless you re-open it.
3. Headline track on SurgVLA: `per_level` (comparable) or `all_tasks`.
4. Backbone escalation to 2.2B if 0.5B misses Gate M4 on Level 1.
5. HandoverSim observation track: RGB-D VLA only, or also a point-cloud variant for direct comparison.
6. Release policy for weights trained on non-commercial data (DexYCB/MANO, SurgVLA, EndoVis).
7. SurgicalSAM prototypes for new objects: self-derived masks only (this plan), or allow SAM3 as an
   offline teacher for those masks if self-derived IoU is too low?

## 13. Next ten actions

Done on 2026-12-14: SurgicalVLA-K (§3.0) with KPFM, knowledge insulation, the action-token head,
target and mode heads, classical tokens, the safety filter and RECAP (`src/surgicalvla/kvla/`); the
SurRoL server and the released 7-D→5-D adapter; the per-checkpoint rollout watcher with offline
videos; first precision-SFT run on level 2-1.

1. Send the SurgVLA permission email; start SurRoL regeneration of T1-1 in parallel.
2. Oracle gate G-M0 on all eight tasks through `scripts/surrol_server.py` (the scripted
   `get_oracle_action` of each task).
3. Audit the dataset (Appendix B); replay recorded episodes through the adapter.
4. 50-trial evaluation per task (`scripts/kvla_rollout_watch.py` with 25 seeds × 2, or a dedicated
   eval entry point); per-task JSON.
5. Reproduce SmolVLA per level (6k LoRA r32, seed 0); write `gate_m0.md`.
6. Finish the level 2-1 LoRA run and the matched full-VLM run; pick the VLM mode.
7. Levels 1 and 3 with the chosen mode; seeds 1 and 2.
8. Value model and indicators from rollouts (RECAP stage 1), then the advantage-conditioned policy.
9. Port SurgicalSAM's prompt encoder (`third_party/surgicalsam/`, MIT) for self-derived masks;
   zero-shot IoU on rendered SurRoL frames.
10. Clone HandoverSim and R2HandoverSim harnesses; copy their result tables verbatim into
    `configs/reporting/published.yaml` with *verify* cleared.

## Appendix A — file map

| File | Change |
|---|---|
| `scripts/eval_surgvla.py` | new: SurRoL rollout loop, adapter, 50 trials |
| `scripts/eval_handover.py` | new: HandoverSim / R2HandoverSim client, observation tracks, metrics |
| `src/surgicalvla/modules/kinematic_prior.py` | new: min-jerk SE(3) prior, Σ from σ̂ |
| `src/surgicalvla/modules/target_head.py` | new: 9-D target + uncertainty, keyframe targets |
| `src/surgicalvla/modules/se3.py` | new (or extend `orientation.py`) |
| `src/surgicalvla/modules/relations.py` | new: pairwise relations, ordering, shuffle |
| `src/surgicalvla/modules/mode_head.py` | new: six modes, debounce, horizon table (reuse `skills.py` where possible) |
| `src/surgicalvla/modules/safety_filter.py` | new: limits, cone (`boundary.py`), RCM, CBF, release gate |
| `src/surgicalvla/perception/surgicalsam.py`, `third_party/surgicalsam/` | new: SurgicalSAM class-prompt segmenter, self-derived prototypes, chunk-rate caching |
| `src/surgicalvla/perception/classical.py` | new: moments, polarity, specular mask, eef image point, hand Kalman |
| `src/surgicalvla/modules/modeling_smolvla_moe.py` | flow source switch, heads, sampler schedule |
| `src/surgicalvla/modules/configuration_smolvla_moe.py` | flags §3.9 |
| `configs/ablations/arms.yaml` | K0–K10 |
| `configs/benchmarks/surgvla/sft.yaml`, `configs/benchmarks/handover/*.yaml` | recipes |
| `tests/test_v4_modules.py` | unit tests listed in M2 |

## Appendix B — SurgVLA dataset audit checklist

1. Shard counts (4×75 for L1/L2-1/L2-2; 8×25 for L3); features (7-D action/state, 224×224 PNG).
2. Instructions per level (recorded in `state/progress.md`, 2026-12-14); keep spacing verbatim.
3. Action/state ranges per dimension; gripper thresholdable at 0.3.
4. Replay recorded actions through adapter + SurRoL; record max eef deviation.
5. Checksums manifest in `analysis/`; licence status and date.

## Appendix C — protocol checklist for every table

Track; level/task IDs; steps, LoRA rank, seeds; trial count and seeds; step limit; simulator
commit; wrist setting; adapter version; flow steps; per-task Wilson intervals and means; paired
McNemar vs control; latency mean/p95; safety violations; "reported" vs "reproduced" on every external
number.

## Sources read for this version (2026-12-14)

SkilledVLA (arXiv 2611.41634); Sapkota et al. VLA review (arXiv 2505.04769); SurgVLA-Bench (arXiv
2606.29247); HandoverSim (arXiv 2205.09747); GenH2R (arXiv 2401.00929, project page); MobileH2R
(arXiv 2501.04595); R2HandoverSim (arXiv 2606.21011, project page); DexH2R (arXiv 2506.23152);
SurgicAI (arXiv 2406.13865); ORBIT-Surgical (arXiv 2404.16027); Open-H-Embodiment / GR00T-H (arXiv
2604.21017); Surgical WAM (arXiv 2608.11204); HospitalBench (arXiv 2611.19274); SurgicalSAM (arXiv 2308.08746,
repository README and LICENSE). Add each to
`references/verified.json` after checking title and authors.
