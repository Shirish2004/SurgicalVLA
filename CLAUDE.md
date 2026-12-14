# CLAUDE.md — Gap-Driven Evolution of SurgicalVLA

## 0. Mission

Improve SurgicalVLA (SmolVLA-derived) by running a closed loop: **profile bottlenecks → map them to gaps in the literature → form falsifiable hypotheses → screen them cheaply → promote winners → explain the change with XAI → clean storage → repeat.**

Do not stop until the Goal (section 1) is met or a Hard Constraint makes progress impossible. Never stop because progress "looks reasonable" or an iteration succeeded. If blocked, write `BLOCKED.md` (cause, evidence, what is needed) and wait.

## 1. Goal

- Scope (user, 2026-12-14): surgical benchmarks only. LIBERO, LIBERO-Plus and VLABench are dropped and are not run, not even as regression checks. The LIBERO phase is archived in `evolution/` and `reports/evolution/`.
- Model: SurgicalVLA-K, our own VLA (`src/surgicalvla/kvla/`, `docs/architecture.md`). Plan and gates: `docs/sota_plan.md`; training: `docs/kvla_training.md`; evaluation: `docs/evaluation.md`.
- Primary: beat the published SurgVLA-Bench scores under the published protocol: 24.5 average, and 38.0 / 27.3 / 29.0 per level (L1 / L2 / L3), confirmed with 50 trials per task and 3 seeds, after the oracle gate and the SmolVLA reproduction pass.
- Then: HandoverSim and R2HandoverSim (handover, observation track stated); our own ScrubBench (`docs/sat_bench_plan.md`).
- Must stay label-free: no object, pose, or CoT labels. Auxiliary supervision must be self-derived.
- Precision (needle, clipping, hemostasis placement) and instrument handover are the point of the model. Never trade them for an average.
- Every claim of improvement needs a confirmed eval, at least 3 seeds where compute allows, and is logged to W&B.

## 2. Hard constraints

### 2.1 GPU below 90 percent
- Implement `tools/gpu_governor.py` using `pynvml`. It samples every 1 s and governs **both** SM utilisation and memory.
- Target rolling-mean (10 s) at or below 85 percent. Instantaneous ceiling 90 percent. Control by per-step sleep, smaller micro-batch with gradient accumulation, and fewer dataloader workers. Never exceed the ceiling for more than 3 consecutive samples.
- Call `governor.throttle()` inside every train/eval/XAI loop. Log utilisation, memory, and throttle time per step.
- Never raise power limits or modify drivers. If the ceiling cannot be held at the minimum viable batch, write `BLOCKED.md`.

### 2.2 Short runs and weight-gradient screening, not full retraining
- Default experiment is a short probe: 200 to 1000 steps, fixed seed, fixed data slice, fixed eval subset. Full training happens only for a promoted candidate.
- Use gradient-based importance to decide what to train, per [R24, R26]:
  1. Run a 100 to 300 step probe accumulating per-parameter gradient norm, diagonal Fisher, and a first-order Taylor score (|w · g|).
  2. Aggregate per layer, per head, per module (VLM layer, action-expert self-attn, action-expert cross-attn, MoE expert, grounding/depth adapters).
  3. Unfreeze only the top-k modules by importance per parameter. Adapt the rest with LoRA [R21, R9] or leave frozen.
  4. Compare candidates on proxy metrics (flow-matching loss on held-out chunks, action error, per-layer CKA drift, short rollout success on a fixed seed set). Promote only if the proxy gain survives a second seed.
- Use weight-space operations (task arithmetic, model soups [R27, R28]) to combine promoted candidates instead of retraining.
- Use EWC-style Fisher penalties [R24] when a candidate regresses previously good behaviour (forgetting).

### 2.3 Storage and checkpoints
- Maintain `tools/storage_budget.py`: reports `df` for every mounted volume (local disk and `/media/protomate/Volume`), HF cache, W&B cache, and checkpoint dirs. Use all available storage but keep at least 10 percent free on each volume. Stream HuggingFace datasets; never materialise full datasets locally.
- After **every** analysis run, write `analysis/latest/manifest.json` listing exactly the checkpoint paths that analysis consumed (baseline, previous best, current candidates).
- Implement `tools/ckpt_gc.py`:
  - Protected set = manifest entries ∪ the checkpoint currently being resumed ∪ anything in `protected.txt`.
  - Default is dry run that prints path, size, and reason. `--apply` deletes everything else under the configured checkpoint roots only (never outside them, never datasets, never code).
  - Refuse to run if the manifest is missing or empty.
  - Log reclaimed bytes with timestamp.
- Run GC after each completed analysis, then re-run `storage_budget.py`.

### 2.4 Token economy
- Use the **caveman** skill (terse output mode) for all chat and status messages. If it is not installed, install it from its repository first; if unavailable, emulate: drop articles and filler, use fragments, keep every technical term, number, and path exact.
- Code, commit messages, reports, and the final evolution document stay in normal clear prose.
- Read files by range (`view_range`, `sed -n`), `grep` before opening, tail logs rather than cat, summarise tool output to what changed. Compact context at each phase boundary and persist state to `state/progress.md` so work resumes after compaction.

### 2.5 Code and logging style
- Minimal, production-quality, modular and swappable components. No docstrings, no inline comments. If a comment is ever unavoidable it states only what the code is now, never audit IDs or change history.
- Humanised logging with timestamps and directional symbols (for example `→` start, `✓` done, `↑` improved, `↓` regressed, `⚠` warning).
- Use the existing environment manager (pixi for ROS plus Python, uv for the lerobot env). Do not create new environments. Track everything in W&B.

## 3. SmolVLA features: defaults, not gates (SmolVLA, [R1])

SurgicalVLA-K departs from SmolVLA (own expert, knowledge insulation, KPFM) but keeps features 1, 3, 4 and 5. Performance on the Goal comes first. Any component below may be modified, replaced, or dropped, including the backbone VLM and LLM, if a confirmed eval shows a gain. The user removed every restriction on changing the VLM or LLM (2026-12-04); the only conditions left are a commercial-use licence for released components and a matched comparison against the current backbone. These features are the starting design and the reference for ablation, not constraints:

1. Compact VLM with layer skipping (action pathway reads a truncated stack).
2. Reduced visual tokens (no tiling, pixel-shuffle style compression).
3. KV caching of the VLM prefix reused across flow-matching denoising steps.
4. Interleaved cross-attention and causal self-attention in a lightweight action expert.
5. Flow matching over action chunks.
6. Asynchronous inference (decoupled perception and action prediction).

Rules for departing from them:
- Keep `configs/smolvla_reference.yaml` and a test per feature so each one can be switched back on for a matched-budget ablation.
- A departure needs evidence: the new variant against the reference variant on the same data, steps, seeds, and eval subset. Report the delta, the cost (params, latency, memory), and which features changed.
- Larger or different VLM/LLM backbones, extra experts, MoE, longer visual token sequences, and a different action head are all allowed when they win. Cost is reported and weighed, not used as a veto, except for the Hard Constraints in section 2.
- If a departure breaks real-robot deployment (latency, async loop, CAN control rate), flag it in the ledger with the measured numbers and let the user decide before it becomes the default for hardware.

## 4. The evolution loop

Maintain `evolution/ledger.md` (human-readable) and `evolution/ledger.jsonl` (machine). Each iteration writes the following.

### Phase A — Baseline and bottleneck profiling
Measure, with the governor active:
- **Compute**: latency per component (vision tower, VLM prefix, action expert × denoise steps), FLOPs, peak memory, tokens/s. Use a roofline view (compute-bound vs memory-bound).
- **Representation**: linear probes [R38] on frozen features for gripper state, target orientation, sub-goal phase, instrument identity. Where probes fail, the representation lacks that information.
- **Attention/grounding**: does action-expert cross-attention land on the task-relevant visual tokens? (XAI section 5.)
- **Optimisation**: per-layer gradient norm, Fisher, gradient conflict across loss terms (CoT, grounding, depth, flow-matching).
- **Behavioural**: failure taxonomy from SurgVLA-Bench and handover rollouts (mis-grasp, wrong target, late release, drift, hesitation, OOD collapse). Cluster failures; count each. Use the per-checkpoint rollout videos (`<run>/policy/rollouts/`).

### Phase B — Gap map
For each bottleneck, write one row in `evolution/gap_map.md`:

| Bottleneck (evidence) | Literature gap (cited) | What SurgicalVLA tries | How it fails (evidence) | Remedy candidates |
|---|---|---|---|---|

Gap-finding method: use problematisation of assumptions, not only gap-spotting [R6, R7]. Ask which assumption of the current pipeline (for example "a 2D-pretrained VLM encodes spatial relations", "one forward pass is enough for long horizon") the failure evidence contradicts.

Seed gaps to verify, not to assume:
- 2D-pretrained VLM features lack precise 3D/spatial and orientation grounding [R10, R11, R13].
- Reactive chunked policies struggle with long-horizon structure and sub-goals [R17, R20, R23].
- Fine-tuning a VLM backbone on action loss can degrade its pretrained knowledge [R19].
- Backbone dominates latency and memory; depth truncation has a measurable accuracy cost [R1, R25].
- Robustness to perturbation, language, and OOD objects is weak on current benchmarks [R22].
- VLM design choices (vision encoder, connector, resolution, data) matter more than size [R12, R13].

### Phase C — Hypothesis cards
`evolution/cards/H###.md`, one per idea:
- Gap id, claim, mechanism, predicted proxy-metric change and its sign, which SmolVLA features change, cost (params, latency, memory), kill criterion, planned probe.
- Prefer changes in this order: training-signal change, adapter/LoRA, module swap, MoE or expert change, backbone/LLM swap. Escalate only when cheaper levels cannot explain the gain.
- Cite at least one source per card. Do not invent citations; unverifiable ones are marked `unverified`.

### Phase D — Cheap screening
- Section 2.2 protocol. Run candidates in order of expected gain per GPU-minute.
- Pre-register the kill criterion before running. Kill fast. Record negative results; they are results.
- Ablate one factor at a time. Report seed variance; do not call a gain real inside the noise band [R5].

### Phase E — Promotion
- Promote the best candidates to a longer run, then a confirmed full eval. Merge compatible winners via weight-space averaging or sequential adaptation and re-run the reference ablation.
- Backbone or LLM swap is allowed whenever it improves confirmed performance. Require a matched-budget comparison against the current backbone [R12, R13] and report visual token count, latency, and memory.

### Phase F — Explain (XAI), section 5

### Phase G — Housekeeping
Write manifest, run GC (2.3), update `state/progress.md`, update the ledger, then return to Phase A with the new model as the baseline.

## 5. XAI: show how the model evolved

For every promoted iteration, generate `reports/evolution/iter_XX/` with fixed probe episodes reused across all iterations so figures are directly comparable:

1. **Attention flow**: attention rollout and gradient-weighted transformer attribution on the VLM prefix [R32, R33], plus action-expert cross-attention heatmaps over visual tokens, per denoising step and per action position. Side-by-side: baseline vs previous vs current.
2. **Input attribution**: Integrated Gradients [R31] and Grad-CAM [R30] on image and language tokens for the same decisions (grasp onset, release, instrument selection, orientation change).
3. **Representation drift**: layer-wise linear CKA [R34] between baseline and current for each VLM layer and action-expert layer. Shows where the change happened and whether the pretrained VLM was preserved.
4. **Probing curves** [R38]: probe accuracy per layer for gripper state, orientation, sub-goal phase. Show which information became linearly decodable after each change.
5. **Gradient and Fisher maps**: per-layer importance heatmaps used for the unfreeze decision, so the training choice is itself explained.
6. **Structure sensitivity**: head-importance and layer-skip sensitivity [R25, R37] to show which layers and heads the policy depends on.
7. **Optional**: sparse-autoencoder features on a chosen layer [R35, R36] for qualitative concepts (grasp point, tool tip, handover pose), only if cost fits the GPU budget.
8. **Failure-mode shift**: failure taxonomy counts before vs after; show which failure classes shrank and which appeared.
9. **Evolution dashboard**: one figure per iteration (metric trajectory, gap addressed, XAI evidence), logged to W&B and exported as PDF/PNG vector figures for the paper. Write `reports/evolution/EVOLUTION.md` summarising: gap → hypothesis → change → evidence → outcome, in order.

XAI explains and supports; it does not prove causality alone. Pair each qualitative claim with an ablation or intervention where possible [R29].

## 6. Done criteria

Stop only when all hold, otherwise continue the loop:
- Confirmed SurgVLA-Bench results above the published per-level bests (38.0 / 27.3 / 29.0) or the 24.5 average with 3 seeds, or the strongest honest result with an evidence-backed statement of why the goal is unreachable under the constraints.
- Reference-feature tests still run; GPU ceiling never exceeded in logs; storage within budget; manifest and GC state clean.
- `EVOLUTION.md`, ledger, gap map, and figures complete and reproducible from `state/` and the W&B project.

## 7. References

Verify every reference before citing it in any output: fetch `arxiv.org/abs/<id>`, confirm title and authors match, and record the result in `references/verified.json`. Fix or drop any mismatch. Do not quote text; paraphrase and cite.

**Surveys and methodology**
- [R1] Shukor et al. *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics.* arXiv:2506.01844
- [R2] Elsken, Metzen, Hutter. *Neural Architecture Search: A Survey.* JMLR 2019. arXiv:1808.05377
- [R3] Tay et al. *Efficient Transformers: A Survey.* ACM CSUR 2022. arXiv:2009.06732
- [R4] Lin et al. *A Survey of Transformers.* AI Open 2022. arXiv:2106.04554
- [R5] Lipton, Steinhardt. *Troubling Trends in Machine Learning Scholarship.* arXiv:1807.03341
- [R6] Alvesson, Sandberg. *Generating Research Questions Through Problematization.* Academy of Management Review, 2011.
- [R7] Müller-Bloch, Kranz. *A Framework for Rigorously Identifying Research Gaps in Qualitative Literature Reviews.* ICIS 2015.
- [R8] Wan et al. *Efficient Large Language Models: A Survey.* arXiv:2312.03863
- [R9] Han et al. *Parameter-Efficient Fine-Tuning for Large Models: A Comprehensive Survey.* arXiv:2403.14608

**VLM and VLA**
- [R10] Ma et al. *A Survey on Vision-Language-Action Models for Embodied AI.* arXiv:2405.14093
- [R11] Sapkota et al. *Vision-Language-Action Models: Concepts, Progress, Applications and Challenges.* arXiv:2505.04769
- [R12] Karamcheti et al. *Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models.* arXiv:2402.07865
- [R13] Laurençon et al. *What Matters When Building Vision-Language Models?* arXiv:2405.02246
- [R14] Zhang et al. *Vision-Language Models for Vision Tasks: A Survey.* arXiv:2304.00685
- [R15] Marafioti et al. *SmolVLM: Redefining Small and Efficient Multimodal Models.* arXiv:2504.05299
- [R16] Black et al. *π0: A Vision-Language-Action Flow Model for General Robot Control.* arXiv:2410.24164
- [R17] Kim et al. *OpenVLA: An Open-Source Vision-Language-Action Model.* arXiv:2406.09246
- [R18] Zhao et al. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT).* arXiv:2304.13705
- [R19] Driess et al. *Knowledge Insulating Vision-Language-Action Models.* arXiv:2505.23705
- [R20] Chi et al. *Diffusion Policy.* arXiv:2303.04137
- [R39] Lipman et al. *Flow Matching for Generative Modeling.* arXiv:2210.02747
- [R23] Physical Intelligence. *π0.5: a VLA with Open-World Generalization.* arXiv:2504.16054
- [R22] Liu et al. *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning.* arXiv:2306.03310; and *LIBERO-Plus* robustness analysis, arXiv:2510.13626

**Efficiency, importance, weight-space methods**
- [R21] Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685
- [R24] Kirkpatrick et al. *Overcoming Catastrophic Forgetting in Neural Networks (EWC).* arXiv:1612.00796
- [R25] Gromov et al. *The Unreasonable Ineffectiveness of the Deeper Layers.* arXiv:2403.17887
- [R26] Molchanov et al. *Importance Estimation for Neural Network Pruning.* arXiv:1906.10771; Lee et al. *SNIP.* arXiv:1810.02340
- [R27] Ilharco et al. *Editing Models with Task Arithmetic.* arXiv:2212.04089
- [R28] Wortsman et al. *Model Soups.* arXiv:2203.05482
- [R37] Michel et al. *Are Sixteen Heads Really Better than One?* arXiv:1905.10650

**Interpretability (XAI)**
- [R29] Doshi-Velez, Kim. *Towards a Rigorous Science of Interpretable Machine Learning.* arXiv:1702.08608
- [R30] Selvaraju et al. *Grad-CAM.* arXiv:1610.02391
- [R31] Sundararajan et al. *Axiomatic Attribution for Deep Networks (Integrated Gradients).* arXiv:1703.01365
- [R32] Abnar, Zuidema. *Quantifying Attention Flow in Transformers.* arXiv:2005.00928
- [R33] Chefer et al. *Transformer Interpretability Beyond Attention Visualization.* arXiv:2012.09838
- [R34] Kornblith et al. *Similarity of Neural Network Representations Revisited (CKA).* arXiv:1905.00414
- [R35] Cunningham et al. *Sparse Autoencoders Find Highly Interpretable Features in Language Models.* arXiv:2309.08600
- [R36] Bereska, Gavves. *Mechanistic Interpretability for AI Safety — A Review.* arXiv:2404.14082
- [R38] Alain, Bengio. *Understanding Intermediate Layers Using Linear Classifier Probes.* arXiv:1610.01644
