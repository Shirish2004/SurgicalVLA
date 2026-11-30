# Spine (for approval before the full draft)

Status 2026-11-30 20:15 IST. Numbers marked **[queued]** come from `scripts/run_stage1_evals.sh` (log `results/plan/stage1_evals.log`). Nothing here is from the old local simulator stack unless it says so.

---

## 1. Research gap

**Framing (changed 2026-11-30 at the author's request):** a general-purpose small VLA that reasons about which object the instruction means, which way it points, and what comes next, for any object. Surgical instrument handover moves to scope and future work. It is no longer the motivation of the evaluated claims.

Small VLAs are attractive for robots with modest compute: SmolVLA has 450 M parameters and a frozen VLM backbone [shukor2025smolvla]. Its only scene input is VLM patch tokens, though. Nothing in the model ties a referring expression ("the bowl next to the ramekin") to an object instance or says how that object is oriented, and it plans 50-step chunks with no predictive signal about the next state.

Our own baseline shows where this costs success. The released SmolVLA checkpoint, run in the canonical LIBERO simulator, scores 65.4% on LIBERO-Spatial (1,000 episodes, 2 seeds). Of its 346 failures, 196 (57%) fall on four of the ten tasks. The worst are "black bowl in the top drawer" (40%) and two tasks where only a spatial relation separates two identical bowls, "next to the ramekin" and "next to the plate" (50% each). Successful episodes take a median of 104 steps, about two or three chunk-level decisions per episode. Whether the failures are wrong-object grasps, imprecise grasps or stalls is **not yet known**: video categorisation is pending (Sec. 3, row C3).

Prior work covers parts of this, each at a price (table below). ECoT grounds objects by decoding boxes as text, using labels synthesised with Grounding DINO, SAM and Gemini, on a 7B backbone that decodes about 350 tokens per step. VIOLA feeds object proposals to a policy trained from scratch, with no language model. Seer predicts future frames without object grounding. ForceVLA routes experts on force, which needs a sensor.

**The gap:** no small, frozen-backbone VLA gets language-bound, instance-level object inputs, a label-free orientation signal and a predictive reasoning signal from demonstrations alone, without paying for text decoding at inference and without crediting unlabelled structure for gains that capacity explains.

**Orientation now belongs in the method.** That means the orientation context (end-effector rot6d plus the headless object axis with its symmetry-aware confidence, already built and trained as the `orient_both` arm) goes into main.tex. Its hypothesis is H5 below. The only evidence on LIBERO-Spatial (symmetric bowls) is a no-regression test, and the 8k arm reached 39.5% against a full-arm number still in the queue.

### Related methods vs. the capabilities in question
Checked against each paper's arXiv text on 2026-11-30 (quotes in the session log). DreamVLA is left out: its page could not be fetched, so its entry is unverified.

| method | instance-level object input | reasoning at inference | foresight target | MoE in action module | extra supervision | size / base |
|---|---|---|---|---|---|---|
| SmolVLA [shukor2025smolvla] | no | none | no | no | none | 450 M, SmolVLM2 frozen |
| ECoT [zawalski2024ecot] | boxes generated as text | text, ~350 tokens/step decoded | future gripper positions (text) | no | synthetic: Prismatic-7B, Grounding DINO, OWLv2, SAM, Gemini | OpenVLA (Llama-2 7B) |
| VIOLA [zhu2022viola] | yes, RPN proposals (K=20 sim) | none | no | no | none (pretrained RPN) | ResNet-18, from scratch |
| Seer [tian2024seer] | no | none | future RGB (t+n), pixel MSE | no | none | 316 M (65 M trained), from scratch |
| ForceVLA [yu2025forcevla] | no | none | no | yes, E=4, top-1, per token, on VLM tokens + force token | none (force is a sensed input) | π0 |
| **ours** | yes, SAM 3 instances of the instruction's noun phrase + end effector | latent only (4 tokens); text in training only | SigLIP embedding of o_{t+10} | yes, shared + top-2 of 4, routed on token state, phase and object context | frozen-model pseudo-labels only | ~792 M (442 M trained), SmolVLA |

---

## 2. Hypotheses

Notation:
- Episode e = (task k, initial state i, eval seed s), with 10 × 50 × 3 = 1,500 paired episodes per model.
- Y_e^M ∈ {0,1}: success of model M on episode e.
- p_M = mean over e of Y_e^M.
- Δ(A,B) = p_A − p_B, with a 95% CI from the cluster bootstrap over the 500 (k,i) clusters (B = 10,000).
- McNemar exact test on the discordant counts n₁₀ and n₀₁.
- "Supported" requires both the CI and the test to agree. When they disagree, or the CI crosses zero without being within the margin, the verdict is "inconclusive".

Power, measured from orient_both: the cluster-bootstrap CI half-width at 1,500 episodes is about 3 points. Effects smaller than ~3 points cannot be detected, and this is stated in the paper.

| | claim | formal prediction | experiment and metric | refuted if |
|---|---|---|---|---|
| **H1** object grounding | Training with label-free object tokens and expert-side auxiliary losses (the full model) beats SmolVLA trained identically | Δ(full, base) > 0: CI lower bound > 0 and McNemar p < 0.05. Primary budget 25k, secondary 8k. | full_25k vs smolvla_25k; full vs smolvla arm at 8k; same data, steps, batch, schedule, seed, harness | CI upper bound < 0 at 25k (worse). A CI that crosses 0 = inconclusive. |
| **H2** content, not slots | The trained model relies on what the object tokens contain, not on their slot order | Δ(zero, full) < 0 (CI upper < 0), and Δ(zero, full) < Δ(shuffle, full) (paired CI of the two probes excludes 0) | test-time probes on full_25k: tokens zeroed / slots permuted | zeroing CI includes 0, or shuffling costs as much as zeroing |
| **H3** latent reasoning is used | Latent tokens trained to predict the t+10 embedding carry information the expert uses | Δ(drop latent, full) < 0 | test-time probe on full_25k: latent tokens removed **[not queued yet]** | CI lower bound ≥ 0. Local-stack prior: +0.9 [−1.9, +3.7], so we expect refutation. |
| **H4** capacity, not specialisation | At equal parameters the routed expert performs like a widened dense expert, and learned routing performs like random routing | \|Δ(MoE, dense-PM)\| ≤ 3 and \|Δ(random routing, full)\| ≤ 3, both with 90% CI inside ±3 (equivalence) | full arm vs full_dense_param_matched arm (8k); random-routing probe on full_25k **[probe not queued yet]** | MoE wins by > 3 with random routing inert (specialisation without use), or random routing costs > 3 (specialisation). A CI wider than the margin = inconclusive, which is likely at our power. |

| **H5** orientation, no regression on symmetric objects | Adding the orientation context (token + FiLM) does not hurt when objects are rotationally symmetric, because the axis confidence vanishes for them | Δ(orient_both, full) at 8k with 95% CI lower bound > −3 | orient_both vs full arm, 8k, paired | CI upper bound < −3 (a real regression). The positive orientation claim needs a task with oriented objects, which is not run: future work. |

**Previous note, now superseded by H5:** the v2 arms (anticipation, sub-goal, orientation) are trained and being evaluated at 8k. I propose keeping them out of the hypotheses and reporting them in one line as exploratory, because main.tex does not describe the planner and 5 pages cannot hold both architectures. The alternative is an H5, "phase context reduces timeouts", which costs about 0.4 pages of method.

---

## 3. Claims–evidence map

Claims without evidence are cut or moved to future work. "JSON" = the exact file the number comes from.

| # | claim in paper | where | evidence (JSON) | number now |
|---|---|---|---|---|
| C1 | Released SmolVLA scores 65.4% on Spatial in the canonical simulator | intro gap, ref row | results/libero/canonical/smolvla/summary.json | 65.4 [61.8, 68.9], 2 seeds (3rd **[queued]**) |
| C2 | 57% of its failures are on four tasks; the worst involve a drawer or a relation between identical bowls | intro gap | results/libero/canonical/smolvla/episodes.jsonl | 196 / 346; tasks 4: 40%, 1: 50%, 8: 50% |
| C3 | Failure categories (wrong object, imprecise grasp, timing, drift) | intro + exp | videos under results/libero/canonical/*/libero_spatial/seed*/videos (10 per task per seed) | **missing**: needs a video review. Without it, the intro says only "failures concentrate on…", never "failures are stalls". |
| C4 | Successful episodes take a median of 104 steps (≈2–3 chunks) | intro gap | same episodes.jsonl | 104 |
| C5 | H1 verdict | Table 1 | results/ablations/libero_spatial/{full,smolvla}/seed0/summary.json; results/libero/canonical/{full,smolvla_25k}/summary.json; paired: compare_arms.py output | **[queued]** (full_25k seed1000 alone: 64.0) |
| C6 | H2 verdict | Table 2 | results/libero/canonical/probes/obj_{zero,shuffle}/summary.json | **[queued]** |
| C7 | H3 verdict | Table 2 | probe not run | **cut unless the probe runs**; then H3 is "untested" |
| C8 | H4 verdict | Table 2 | results/ablations/libero_spatial/full_dense_param_matched/seed0 vs full/seed0; random-routing probe | arm **[queued]**, probe not run |
| C9 | The simulator stack alone moves the same checkpoint by 7 points | protocol paragraph | results/baselines/smolvla_libero/summary.json (local, 58.5 [54.6, 62.4]) vs C1 | 58.5 vs 65.4, same seeds and initial states |
| C10 | Added parameters / FLOPs / latency per module | cost paragraph | docs/architecture.md (batch-2 smoke: chunk 242 ms, perception 236 ms) | re-measure at batch 1, alone on the GPU **[not run]** |
| C11 | 8k-step v2 arms | one line or H5 | results/ablations/libero_spatial/{orient_both,anticipate,subgoal}/seed0 | orient_both 39.5 [36.5, 42.5]; others **[queued]** |
| C12 | Inference never decodes text after the curriculum | method | code: q(n)=0 after N_c; instrument `inference_cot_active: false` in results/libero/canonical/full/.../instrument/metrics.jsonl | verified in the logs |

Cut from the paper: every local-stack probe number (they appear in the old draft's F1–F4). The claim "all failures are timeouts" is cut too: the harness records any non-success at the 280-step limit as "timeout", so it holds by construction and says nothing about failure modes.

---

## Math–code notes already found (full check in paper/math_code_check.md, next stage)
- The addendum's gated adapter h' = h + tanh(α)·CrossAttn(h, z) is **not implemented**. Object tokens enter the frozen prefix and reach the expert through SmolVLA's existing layer-wise cross-attention. The paper will not contain that equation.
- Flow time is drawn as τ = 0.999·Beta(1.5, 1) + 0.001 (src/surgicalvla/modules/modeling_smolvla_moe.py:624), with x_τ = τε + (1−τ)A and target ε − A. main.tex currently says only τ ∈ [0,1] and will be fixed.
- The load-balance loss in the trained MoE layer is E·Σ f_e P_e with f_e the top-k dispatch fraction (moe_layers.py), which matches main.tex.
