# NEXT.md — Direction (surgical scope, 2026-12-14)

**The primary target is surgical, not generalist, and the model comes first.** `docs/sota_plan.md`
(v3) defines the model (SurgicalVLA-K, kinematic-prior flow matching), the simulator benchmarks
(SurgVLA-Bench, HandoverSim, R2HandoverSim, then SurgicAI/ORBIT) with the published scores to beat,
and the phase gates M0–M7. `docs/sat_bench_plan.md` (v0.2) is the own benchmark, built after Gate M4.
LIBERO, LIBERO-Plus and VLABench were dropped on 2026-12-14 and are not run, not even as regression
checks. Start with `sota_plan.md` §9 (Phase M0) and §13.

**Status 2026-12-14.** SurgicalVLA-K is built (`src/surgicalvla/kvla/`). SurRoL runs headless (EGL)
from `scripts/surrol_server.py` in the `libero` pixi environment, and the released 7-D→5-D adapter is
`src/surgicalvla/evaluation/surgvla.py`. First runs: level 2-1 LoRA (training), then a matched
full-VLM run on level 2-1, then levels 1 and 3. Every 500-step checkpoint is rolled out on one
trained task (T2-1, T1-1, T3-1) with videos stored under the run's `rollouts/`. Still open in
Phase 0: the oracle gate (a), the dataset audit (b) and the SmolVLA reproduction (d).

Applies on top of CLAUDE.md and PAPER.md. Reporting rules in PAPER.md still hold. Every item below is
a hypothesis with a kill rule, not a promised gain; effect sizes quoted are the author's priors, not
results.

## 0. Corrections to the working picture

1. **The paper's claim is surgical.** The generalist benchmarks are dropped: LIBERO is
   near-saturated (reported top averages ~97–99.6) and the best 0.5B result here was 85–87 on one
   suite. What carries over from that phase is in `sota_plan.md` §1.1.
2. **SurgVLA-Bench is the primary benchmark.** SurRoL/PyBullet, 8 laparoscopic tasks in 3 levels,
   800+ demos, four published VLA baselines. Published: best single-model average **24.5**; best
   per-level **38.0 / 27.3 / 29.0**; hard cells T1-2 needle **8**, T2-2 needle + distractors **10**,
   T3-2 hemostasis **2**; SmolVLA row 0/8/0/0/0/10/0/0 = **2.25**.
3. **The first result is a reproduction.** No SurgVLA-Bench row has been run here. Reproduce the
   SmolVLA row with our own per-level LoRA training before any comparison. The authors report 82%
   on T1-1 under single-task training, so the multi-task 0 is an interference/gripper failure.
4. **Licence is a hard gate.** The SurgVLA code and dataset declare no licence. Ask the authors for
   written permission; prepare the MIT SurRoL regeneration fallback. Do not release weights until
   one route is closed.
5. **50 trials is noisy.** At p ≈ 0.5, 50 trials give roughly ±14 points at 95%. Promote only on a
   paired difference of ~12 points or a consistent sign across 3 seeds.
6. **Training-seed variance still binds.** Identical recipes differed by 3–6 points in the earlier
   LIBERO phase. Use 3
   seeds for a default change, 2 for an arm, and report the spread.

## 1. Phase 0 — validity (run first, about 4 GPU-days)

a. **Install and oracle.** Install SurRoL + the SurgVLA eval environment (OSMesa). Run a
   scripted/oracle rollout on all eight tasks. Gate G-S0a: ≥90% success on every task. This is the
   strong harness test; a near-zero model row is not.
b. **Dataset audit.** 11.6 GB, 4 RLDS levels (300/300/300/200 episodes), 224×224 main + wrist,
   7-D state, 7-D action. Verify shard counts, instructions, ranges, checksums. Appendix C of
   `sota_plan.md`.
c. **Action adapter.** Implement `scripts/eval_surgvla.py` with the released 7-D→5-D conversion,
   yaw clip ±0.4, gripper `action[4]-0.3` → ±0.5. Unit-test the round-trip against a recorded
   episode. One adapter for every arm and baseline.
d. **Reproduce the SmolVLA row.** Per-level LoRA r32, 6k, seed 0, 50 trials/task. Gate G-S0c:
   overall within 6 points of 2.25 and T1-2 / T2-3 non-zero. If it fails, fix protocol before
   architecture.
e. **Language-use probe.** T2-1/T2-2 with correct / blank / wrong instruction. If success does not
   move, the benchmark cannot reward grounding; reframe relations as clutter robustness.

Write `analysis/reports/gate_s0.md`. Do not start section 2 before it exists.

## 2. Recipe lock (decide the base)

Per-level, 0.5B, LoRA r32, FP32 master weights, flow matching. One factor at a time, 6k steps,
2 seeds, Level 1 unless stated:

| Factor | Levels | Why |
|---|---|---|
| Action head | flow, L1 chunk | flow is not the only option; L1 must win by ≥3 points to replace it |
| LoRA rank / alpha | 16, 32, 64 with alpha = 2r | capacity |
| LoRA LR | 1e-4, 2e-4 | adapters often want higher LR |
| EMA | none, 0.999 | cheap seed-variance reduction |
| Steps | 6k, 12k, 20k | learning curve |
| Batch | 32, 64 with LR scaling | gradient noise |
| Gripper loss weight | 1, 3 | chatter |
| Execution horizon | 5, 8, 10, 16 | per level |

Escalate to 2.2B only if 0.5B cannot beat 38.0 on Level 1 (7× train cost, 4× latency).

Closed, do not repeat: more denoising steps, deeper VLM, consensus decoding, event memory, language
FiLM, planner v2/v3.

## 3. Surgical grounding with a label-free signal

1. **Grasp-derived target pseudo-label.** First gripper-close event; the candidate whose projected
   centroid is nearest the end effector is the target. Validate against simulator state on a sample.
2. **Language-conditioned instance scorer.** Cross-attend from instruction tokens to candidate
   tokens; CE on the pseudo-label; feed the soft selection to the expert.
3. **Relation features.** Pairwise 3-D offset, distance, direction, relative size; zero-initialised
   projection.
4. **Order invariance.** Canonical order + slot shuffling; permutation probe target ≈0.
5. **Candidate count.** K=6; raise to 8 only if recall on failures is <95%.

Gate G-S2: T2-1/T2-2 mean +5 points, permutation probe ≤2 points, no regression elsewhere. Only run
as a grounding claim if the language probe moved; otherwise frame it as clutter robustness.

## 4. Behaviour: gripper, scheduling, precision

1. **Gripper as a discrete decision.** Separate open/close head, BCE, hysteresis with a minimum
   dwell of 6 steps. Inference-only hysteresis first, then the trained head. Directly targets
   SmolVLA's 0% T1-1 and the published needle-gripper failure.
2. **Skill readout + boundary replanning.** Stop-gradient 6-way skill head (reach, grasp, transport,
   align/insert, release, retract) from gripper events, speed minima and orientation peaks. Replan
   when the skill changes for two chunks. Per-skill median duration sets the execution horizon.
3. **SE(3) action chunks.** Δposition (3) + 6-D rotation (6) + gripper logit (1); L1 + geodesic
   loss. Targets needle and clipping orientation.
4. **Target head + TCFM.** 9-D target at the next keyframe; GT with noise/dropout in training,
   predicted at test; feed back as a token. A4 must beat A3 by ≥2 points on precision or the claim
   dies.
5. **Progress/stall head.** Scheduler only; never gates the action loss. Abort after N stalled
   chunks.

## 5. Data and training protocol

- **Two tracks, always labelled.** `per_level`: one model per level, matches the published protocol
  and is the only track comparable to the published table. `all_tasks`: one model on all eight
  tasks; compare only to our own baselines.
- **Per-level models are the default.** Training all tasks jointly is an engineering result, not a
  published comparison.
- Keep FP32 master weights and EMA on in every run.
- LoRA r32 on vision and text is the default (800 demos is small). Full VLM fine-tuning runs only as
  a matched comparison against it (same data, steps, seed).
- Execute 10 steps per plan on every dataset (the screened winner over 50 in the LIBERO phase).
- Every run logs recipe hash, seed, steps, level, simulator commit, wrist-stream setting, adapter
  version, latency.

## 6. Benchmarks: where to compete

| Benchmark | Why | First step |
|---|---|---|
| **SurgVLA-Bench** | primary; published VLA scores, 8 laparoscopic tasks, open eval code | oracle, then reproduce the SmolVLA row (`sota_plan.md` §10) |
| **SurgicAI** | secondary; explicit handoff, published BC 0.83 / hierarchical 0.60 | time-boxed install; BC baseline first |
| ORBIT-Surgical | stretch; explicit needle handover, staged BC 40% | only if Isaac Sim fits and the primary is done |
| SutureBot / Open-H | offline precision / pretraining only | offline metrics; no hardware claims |

For the primary: reproduce a published row under the published protocol first. If it cannot be
reproduced, report "our protocol only" and no SOTA language.

## 7. Statistics

- 50 trials/task as published; 100 trials for a finalist cell below 5%.
- Wilson interval per cell; paired bootstrap over trials; McNemar exact; report the disagreement rate.
- 3 training seeds for a default change; 2 for an arm; report mean and spread.
- Common initial states and trial order across arms; record the trial seed list.
- A cell at 0/50 and 3/50 are not distinguishable; do not rank them.
- Never kill an arm from a 50-trial screen; re-open any kill within 2 SE once at 100 trials.

## 8. Gates

| Gate | Criterion | Pass | Fail |
|---|---|---|---|
| G-S0a | Oracle ≥90% on all 8 tasks | harness valid | fix env/assets/predicates |
| G-S0b | Dataset audit + 7-D→5-D round-trip | data valid | fix schema/adapter |
| G-S0c | SmolVLA row reproduced (2.25 ± 6; T1-2, T2-3 non-zero) | proceed | fix protocol before architecture |
| G-S1 | Recipe beats A0 by ≥3 points on Level 1, 3 seeds, paired CI > 0 | new base | keep A0 |
| G-S2 | Relations/scorer: T2-1/T2-2 +5, permutation probe ≤2 | adopt | report negative |
| G-S3 | Finalist beats 38.0 / 27.3 / 29.0 per level, or 24.5 average | Tier C/D | claim Tier B only |
| G-S4 | SurgicAI handoff > 0.83 and > 0.60 matched | secondary claim | future work |

Claim tiers are in `sota_plan.md` §11. No tier without the matching matrix. The surgical wording is
stricter because 50 trials is noisier.

## 9. Housekeeping

- Move the HF cache and old checkpoints to Seagate before sweeps; keep only checkpoints in
  `analysis/latest/manifest.json`. Run `tools/storage_budget.py` before every job.
- Keep the GPU governor, one job at a time, pause on the first sample over 90%.
- Log every run to W&B with recipe hash, seed, steps, level, simulator commit, adapter version.
- Update `evolution/ledger.md` and `results/claims.json` after each gate; PAPER.md statuses follow
  `claims.json`.
- Do not commit the 11.6 GB dataset; stream it from HF or keep it on Seagate.

## 10. Order of work

1. Phase 0: licence request; install; oracle; dataset audit; adapter.
2. Reproduce the SmolVLA per-level row; write `gate_s0.md`.
3. Language-use probe on T2-1/T2-2.
4. Phase 1: A0 recipe on all levels; L1-vs-flow, LoRA rank, EMA arms on Level 1.
5. Phase 2: relations/scorer (T2), skill/scheduling (T3), SE(3)+gripper (T1/T3), TCFM (A4 vs A3).
6. Phase 3: finalist 30k × 3 seeds, 50 trials/task, `per_level` and `all_tasks`, cross-level L1→L2.
7. Optional Phase 4: SurgicAI handoff; SutureBot/Open-H offline metrics.
8. Confirmation runs and the paper table.

## 11. Decisions that stay with the author

- Licence route: written permission, or regenerate the 8 tasks on MIT SurRoL?
- Release policy: code only, or code + weights trained on an unlicensed dataset?
- Headline track: `per_level` (comparable) or `all_tasks` (single model, no published baseline)?
- Backbone: stay at 0.5B unless it cannot beat 38.0 on Level 1, or spend 7× on 2.2B?
- Is one SurgicAI handoff table worth the ROS/AMBF install, or is SurgVLA-Bench enough?
- Latency budget: 0.43 s p95 is the stated limit for LoRA-500M; 2.2B is 1.3 s.
- Deadline and GPU-days actually available; the full surgical path is ~35–45 GPU-days.
