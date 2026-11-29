# Anticipatory, sub-goal and orientation-aware architecture (v2): plan

Branch: `feat/final-architecture-ablations` (single branch). Every component below is a config
switch, has an arm in `configs/ablations/arms.yaml`, unit tests, and a prediction in
`docs/results_analysis.md` written before any arm runs. Everything is experimental until its
ablation passes.

## 1. Verified findings that set the requirements

Source: `results/libero/spatial_full25k_eval/all_episodes.csv` (full model, 25k steps, seeds
1000/2000, local simulator stack), recomputed on 2026-11-29.

| # | Finding | Consequence |
|---|---|---|
| F1 | 232/1000 episodes fail, **all** at the 280-step timeout; 145/232 (62.5 %) on tasks 4, 5, 8, 9 | stalls/loops, no recovery: progress + stall awareness, replanning |
| F2 | successes take a median of 102 steps, i.e. ~2 observations at the 50-step open-loop horizon | horizon sweep on fresh layouts |
| F3 | target detected in 99.9 % of chunks of failed episodes (100 % in successes) | failures are control stalls, not perception misses |
| F4 | object tokens zeroed: −12.4 pp; slots shuffled: −1.2 pp (n.s.) | content matters, slot identity does not |
| F5 | random routing +0.9 pp (n.s.), router entropy 0.999 | routed experts carry no specialisation (identical upcycled copies, zero-init outputs, zero-init router) |
| F6 | latent CoT tokens dropped at test time: +0.9 pp (n.s.) | latent tokens unused; predictions are never fed back |
| F7 | LIBERO-Spatial objects (bowls) are rotationally symmetric | orientation must be validated elsewhere (§7) |

## 2. Overview

```
frame t ─ SigLIP ─┐
instruction ──────┤  VLM prefix (frozen)  [img | text | object tokens | orient tokens | state | latent/anticipation queries | sub-goal queries]
object tokens ────┤        │
orient tokens ────┘        ├─ anticipation head  (k = 5,10,25,50) ─► predicted future tokens ─┐
                           ├─ sub-goal planner  (next hindsight keyframe) ─► sub-goal tokens ──┤ (stop-grad option)
                           └─ indicator heads   (progress, stall, phase, time-to-sub-goal)     │
action expert (flow matching) ◄── cross-attends prefix ◄── appended future/sub-goal tokens ◄───┘
                           ◄── FiLM(orientation context) on every expert layer (orient_conditioning)
```

All targets are computed from raw demonstrations (proprio state, actions, images) and the
existing frozen-perception cache. No object, pose, orientation, sub-goal or CoT label is used.

## 3. Demonstration-derived targets: `pseudolabels/demo_targets.py`

A `DemoTargets` reader holds, per episode, the raw `observation.state` and `action` arrays (read
once from the LeRobot dataset's parquet columns, no images; for streaming it writes a small
`.npz` index under `<sidecar_root>/.demo/<dataset>/<revision>`). It returns, keyed by
`(episode_index, frame_index)`, exactly like `SidecarTargets`:

| key | shape | definition |
|---|---|---|
| `demo.future_pos` | (H, 3) | eef position at t+k minus at t, k ∈ `anticipation_horizons`, clipped at episode end |
| `demo.future_rot6d` | (H, 6) | eef rotation at t+k (6-D, Zhou et al.) |
| `demo.grip_event` | (H,) | 1 if the gripper command changes state in (t, t+k] |
| `demo.horizon_valid` | (H,) | t+k inside the episode |
| `demo.progress` | () | t / (T−1) |
| `demo.subgoal_pos`, `demo.subgoal_rot6d` | (3,), (6,) | eef pose at the next hindsight keyframe minus/at t |
| `demo.time_to_subgoal` | () | (keyframe − t) / 50, clipped to [0, 1] |
| `demo.subgoal_phase` | () | segment index of the next keyframe (clipped to `num_phases−1`) |
| `demo.subgoal_offset` | (3,) | object-relative offset: target centroid/depth (cache, past-only frame) minus the keyframe eef image projection proxy; zero confidence when no cache row |
| `demo.stall` | () | 1 if the demo progress rate is used as reference and the state moved < ε over the last 10 steps while progress < 0.95 (rare in demos; augmented by synthetic stalls, §6) |

Keyframes come from `pseudolabels.phases.phase_boundaries` (gripper events + speed minima) on
the same arrays, so no cache field is needed. The proprio layout is a config field
(`proprio_layout`: position slice, rotation slice and format `axis_angle | quat | euler | none`,
gripper dims), set per benchmark in `configs/benchmarks/<b>/sft.yaml`; with `none` (joint-space
robots) every orientation term switches itself off. LIBERO: `pos 0:3, rot 3:6 axis_angle,
gripper 6:8`.

## 4. Orientation-aware conditioning (novelty 1)

### 4.1 Encodings (`modules/orientation.py`)
- `axis_angle_to_matrix`, `quat_to_matrix`, `matrix_to_rotation_6d`, existing
  `rotation_6d_to_matrix`, `geodesic_rotation_angle`.
- Headless axis: for a unit axis v, `headless(v) = upper-triangle(vvᵀ)` (6-D) and in-plane
  `(cos 2θ, sin 2θ)`; both are invariant to v → −v.
- `headless_axis_loss(pred, v) = 1 − (pred_unit · v)²` (sign-invariant).

### 4.2 Label-free object orientation (`perception/orientation.py`)
Per instance (mask + Depth Anything relative depth, the same frame the object token uses):
1. back-project mask pixels with a pinhole of unit focal length in normalised image coordinates
   and relative depth as z, PCA → principal axis v₃ (3), elongation e₃ = 1 − λ₂/λ₁;
2. 2-D second moments of the mask → θ, elongation e₂ = 1 − λ₂/λ₁;
3. confidence `c = e₂² · min(1, area/200 px) · score`.

Descriptor (`ORIENT_DIM = 11`): `[cos2θ, sin2θ, e₂, headless(v₃) (6), e₃, c]`. A round mask
(bowl from above) gives e₂ ≈ 0 ⇒ c ≈ 0, so symmetric objects get ~0 orientation weight.
TAPNext++ track-pair direction is a fallback only where tracks exist (targets, not inputs).

### 4.3 Cache: additive, never rewriting existing caches
Existing caches (schema 3) are untouched and stay readable by every existing config.
Orientation inputs live in an **additive orientation cache** (same `FeatureCache` container,
cache name `orient-v1-<hash>`, manifest `labeler.orientation.version = 1`) written by
`scripts/make_orientation_cache.py`, which re-runs the past-only extractor with orientation
output. A config with `orient_object_axis: true` sets `aux.orient_expect` so the reader
refuses a missing or different orientation cache (`check_manifest`) instead of reading zeros.
The extractor's live path computes the same descriptor at inference. Until the orientation
cache exists for a suite, `orient_object_axis` stays false for it (train/test parity).

### 4.4 Orientation tokens and FiLM (`orient_conditioning: none | tokens | film | both`)
Orientation context per sample:
`o = [rot6d(R_eef) (6), per object: c·headless(v) (6), c·(cos2θ, sin2θ) (2), c, axis-to-gripper |cos| (1)]`.
Relative orientation `R_rel = R_eefᵀ R_obj` needs a full object rotation, which a headless axis
does not define; we use the axis expressed in the gripper frame instead
(`R_eefᵀ v`, headless), which is the part that matters for an aligned grasp.
- `tokens`: one extra prefix token from an MLP on `o` (VLM width), plus orientation features
  concatenated into each object's pose vector before the object projector (geometry Fourier).
- `film`: `γ, β = MLP(o)` per expert layer, applied to the expert layer input as
  `h ← h·(1+γ) + β`, zero-initialised so the model equals the base at step 0.

### 4.5 Orientation losses (training only, read the action expert)
- geodesic loss of predicted eef rotation at t+k vs `demo.future_rot6d` (k ∈ horizons);
- headless axis loss on the target object axis (from the cache's target mask, 2-D, weighted by c);
- rotation-dim weighted flow matching: `fm_rot_weight` multiplies the flow loss on the action
  dims listed in `rotation_action_dims` (LIBERO 3:6); per-dimension flow losses are logged
  (`fm_dim/<i>`), plus `fm_rot` vs `fm_trans`.
Weights default small (0.05–0.1); gradient cosines vs the flow loss are logged.

## 5. Multi-horizon anticipation (novelty 2), extends `latent_cot.py`

`anticipation: true` with `anticipation_horizons: [5, 10, 25, 50]`.
- Queries: `A = len(horizons)` learned query tokens appended to the prefix (after latent CoT).
- Head `AnticipationHeads` on each query output h_k (VLM width 960):
  future visual latent (960, cosine to the EMA target of frame t+k when available — the
  dataset only loads frame t+`latent_cot_horizon`; other k use the proprio/gripper targets),
  future eef Δposition (3), future eef rotation (6-D, geodesic), gripper event logit (1).
- **Feedback**: `anticipation_feedback: true` projects the predicted futures
  `[Δpos, rot6d, σ(grip)]_k` back to VLM width and appends them as A extra prefix tokens that
  the action expert attends to (`anticipation_stopgrad` detaches them). Because the
  cross-attention expert reads the prefix KV cache, these tokens are built in a second, cheap
  prefix segment: queries → heads → feedback tokens → appended with causal attention.
- Consistency loss (evaluation-time signal too): at inference the policy keeps the last chunk's
  prediction for k = n_action_steps and compares it with the observed proprio one chunk later;
  logged per task as `anticipation_consistency` (uncertainty signal; no gradient).
- Probe: `anticipation_ablation: none | zero | shuffle` (zero the feedback tokens or permute them
  across the batch), wired into every eval like the existing probes.

## 6. Hindsight sub-goals and indicators (novelties 3, 4)

Sub-goal planner (`subgoal: true`): `S = 2` learned queries; head predicts the next keyframe's
eef Δposition (3), rotation (6-D), time-to-sub-goal, phase id (classification over
`num_phases`), and object-relative offset (3). Feedback tokens as in §5. Low rate at inference:
recomputed every `subgoal_every` chunks (default 1 = each chunk; the cost is two prefix
tokens). Compact memory: a GRU cell over `[phase posterior, progress, sub-goal completion]`
carried across chunks at inference (reset per episode), one prefix token; during training the
memory input is the hindsight values of the previous chunk (teacher forcing, 50 frames back).

Indicators (`indicators: true`): heads on the pooled expert output predict progress (sigmoid,
MSE to `demo.progress`), time-to-sub-goal, sub-goal completion probability (keyframe within the
chunk), phase posterior, and stall. Stall training data: demos rarely stall, so negatives are
synthetic and label-free: with probability 0.1 the observation is paired with the state of
frame t−10…t (the robot did not move) and the progress target is held, labelled stall = 1.
Inference: the indicators are logged per chunk; `replan_on_stall` (default off) cuts the
current chunk short when p(stall) > 0.5. No recovery behaviour is invented.
RL: `rl.shaping: none | progress | progress_subgoal` adds Δprogress and completion bonuses.

## 7. Orientation validation (cannot use LIBERO-Spatial)
1. Estimator validation (no training): compare §4.2 against simulator ground truth yaw on
   rendered elongated objects and LIBERO objects; report angular error vs elongation, and
   confidence on bowls (expected ≈ 0).
2. Controlled task: an elongated asymmetric object with randomised yaw, scripted state-based
   expert, train on yaw ⊂ [−45°, 45°], test on held-out bins; per-yaw-bin success.
3. Oracle arm: ground-truth orientation as input and target (simulator only).
4. LIBERO-Spatial / Long / LIBERO-Plus as no-regression checks.

## 8. Hygiene (§7 of the brief)
- MoE symmetry breaking: `moe_symmetry_break: none | noise | reinit` (noise σ on routed
  experts' gate/up weights + small-normal router init; `reinit` re-initialises a fraction of
  rows); entropy-floor router loss `moe_entropy_floor` (penalise per-token routing entropy
  below a floor, and batch-level usage entropy below its maximum); `dense_param_matched` always.
- Staged curriculum: `aux_warmup_steps` (flow only) then `aux_ramp_steps` linear ramp of every
  new loss weight; the trainer warns (`grad/warn/<loss>`) when a loss has negative cosine with
  `fm_loss` for more than `grad_warn_evals` consecutive diagnostics.
- Cost: smoke reports params, peak VRAM, latency per module.

## 9. Arms (all set every switch; each differs from its `compare_to` in one factor)

`orient_tokens`, `orient_film`, `orient_both` (vs `full`), `anticipate`, `subgoal`,
`indicators` (vs `full`), `full_v2` (everything), `full_v2_no_<component>` (vs `full_v2`),
`moe_symmetry_broken` (vs `full`), `full_dense_param_matched` (vs `full`),
`oracle_orientation` (vs `orient_both`, sim cache only).

## 10. Risks
- The orientation estimator on a single RGB frame with relative depth is noisy; c may be high
  on perspective-elongated symmetric objects. Measured in §7.1 before any training arm.
- Extra prefix tokens change the KV length: exact parity with SmolVLA is kept by not appending
  anything when a switch is off (tested).
- The anticipation feedback could let the policy shortcut through predicted gripper events;
  stop-gradient arm separates this.
- Synthetic stalls may not match real policy stalls; the stall head is a diagnostic first.
- Compute: one GPU; an 8k-step arm ≈ 2.8 h (1.26 s/step measured), a 2-seed Spatial eval ≈ 1 h.

## 11. Report (updated as work lands)

### What was built
(filled per phase)

### What is unvalidated
Everything in §4–§8 until its arm runs.

### Known risks
§10.
