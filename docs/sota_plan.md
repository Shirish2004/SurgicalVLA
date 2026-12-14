# SurgicalVLA → surgical VLA: the benchmark-first plan

Status: **plan only. No number in this document is a result.** Every quoted number is either a
measured repo result (with its protocol), a *reported* external number that this project has **not**
reproduced, or a target hypothesis. `PAPER.md` and `results/claims.json` remain the only sources of
truth for claims; nothing here may be copied into the paper until it has a confirmed evaluation.

Companion documents: `NEXT.md` (gates), `dev.md` (measured history), `docs/vla_gap_report.md`
(gap list G1–G9), `docs/limitations.md` (what is unvalidated), `docs/results_analysis.md`.
This document supersedes their *ordering* where they differ and fixes the benchmark target and the
architecture plan. It does not override their reporting rules.

**Scope change (2026-12-14).** The primary target is no longer LIBERO or any generalist benchmark.
It is a surgical benchmark with published VLA baselines and published scores. LIBERO, LIBERO-Plus
and VLABench are demoted to regression and sanity checks: they say the model has not broken, not
that it is good. The reasons are in §1, the benchmark and the exact scores to beat are in §2–§3,
and the architecture that is supposed to beat them is in §6.

---

## 0. Verdict in one page

1. **A generalist-robotics paper is the wrong paper.** LIBERO is near-saturated (reported top
   averages ~97–99.6; pi0 94.2) and the best 0.5B-class result in this repo is 85–87 on one suite.
   No amount of head-adding closes that gap, and even closing it would not be a surgical
   contribution. The application, the data and the reviewers are surgical.

2. **The primary benchmark is SurgVLA-Bench** (arXiv 2606.29247, MICCAI 2026): SurRoL/PyBullet,
   8 laparoscopic tasks in 3 levels, 800+ demonstrations, four published VLA baselines. It is the
   only released surgical VLA benchmark with a published score table and open eval code. The exact
   table is in §2.3.

3. **The published bar is low in absolute terms but the tasks are genuinely hard.** Best single-model
   average is **24.5** (OpenVLA); best per-level scores are **38.0** (L1), **27.3** (L2), **29.0**
   (L3); the best per-task mean, **42.25**, is assembled from different models and is not a
   single-model result. The hard cells are needle pick (**8** best), needle with distractors
   (**10** best), and hemostasis (**2** best). Those are exactly precision, relational
   disambiguation and long-horizon failures.

4. **The model components already planned map onto the published failure modes.** Relation tokens +
   a target scorer answer T2-1/T2-2 (distractors). SE(3) actions + a discrete gripper head answer
   T1-2/T2-2 (slender needle, gripper rotation). A target head + target-conditioned flow matching
   (TCFM) answers T1-2/T2-3/T3-2 (contact point, millimetre placement). A skill readout + boundary
   replanning answers T3-1/T3-2. This is a better fit than LIBERO ever was.

5. **The first result is a reproduction, not a contribution.** SmolVLA is our backbone and its
   published row is 0/8/0/0/0/10/0/0 = 2.25 average. We must reproduce that row with our own
   per-level LoRA training before any comparison. The authors also report 82% on T1-1 under
   *single-task* training, so the multi-task 0 is an interference/gripper failure, not proof that
   the backbone cannot see gauze.

6. **Licence is a hard gate.** The SurgVLA-Bench repository declares no licence and the dataset has
   no licence card. Do not redistribute the dataset and do not release weights trained on it until
   the authors give written permission, or until the eight tasks are regenerated on MIT-licensed
   SurRoL. SurRoL itself is MIT, so the fallback is real.

7. **No SOTA language until three things exist:** an oracle rollout that succeeds on all eight
   tasks, a reproduced SmolVLA row, and a 3-seed finalist evaluated at 50 trials/task under the
   published protocol. The claim tiers in §11 are the only permitted wording.

**Minimal path (≈20–25 GPU-days):** validity + oracle → reproduce SmolVLA row → 0.5B LoRA recipe on
Level 1 → relations/scorer and SE(3)/gripper arms → beat 38.0 on Level 1 with 3 seeds.
**Full path (≈35–45 GPU-days):** all three levels, TCFM, skill scheduling, cross-level transfer,
and one optional handover benchmark.

---

## 1. Why the target moved, and what each benchmark is for

The pivot is not "surgical is fashionable". It is that the evidence this project can produce is
worth more in a domain where the baseline is 24.5 and the failure modes are named, than in a domain
where the baseline is 97 and the remaining failures are noise.

| Benchmark | Role | Why | Decision |
|---|---|---|---|
| **SurgVLA-Bench** (SurRoL) | **Primary** | Published VLA baselines, exact scores, open eval code, 8 tasks, 800+ demos, licence pending | Headline table; all architecture claims decided here |
| **SurgicAI** (AMBF/ROS) | **Secondary** | Explicit handoff subtask, published BC/RL/hierarchical scores, MIT code | Only if the ROS/AMBF install works; handover precision claim |
| **ORBIT-Surgical** (Isaac Sim) | **Stretch** | Explicit needle handover, 40% staged BC bar | External reference first; run only if Isaac Sim fits the GPU and the primary is done |
| **SutureBot** | **Pretraining / offline** | 1,890 real dVRK demos, CC-BY-4.0, ACT/pi0 numbers | Offline action and needle-pose metrics only; no dVRK hardware |
| **Open-H-Embodiment** | **Pretraining / offline** | 4.5 TB, 780 h, 125,815 episodes, CC-BY-4.0 | Offline metrics and initialisation; GR00T-H is a reported reference |
| LIBERO / LIBERO-Plus | Regression check | Already measured; near-saturated at the top | Sanity only; no headline claim |
| VLABench | Regression check | Harness stub; different action space | Smoke test only |
| SRT-H, RoboNurse-VLA, SharpSurg, TDHD, GR00T-H | Reported references | Real-robot or different-protocol results | Cite, never compare numerically |

### 1.1 What the repo has actually measured (regression baseline, not a claim)

All LIBERO numbers are **LIBERO-Spatial**, single suite. Screens are 300 episodes on fresh layouts
(seeds 7002–7004, `init_states=false`, SE ≈ 2.1 points); canonical runs are 1,500 episodes on seeds
1000/2000/3000 (SE ≈ 1.0 point).

| Model | Train | h10 | h50 | Protocol |
|---|---|---|---|---|
| SmolVLM2-500M, dense, frozen VLM | 6k | 73.0 / 77.3 | — | canonical, 2 seeds |
| + LoRA r32 text+vision | 6k | **87.3 / 84.3** | — | canonical, 2 seeds |
| SmolVLM2-2.2B, 12 layers | 6k | 80.7 / 86.7 | — | canonical, 2 seeds |
| Re-trained SmolVLA control | 30k | **86.9** | 73.9 | canonical, 3 seeds |
| Released SmolVLA | — | 85.1 | 64.5 | canonical, 3 seeds |
| full_25k + 3k FP32 | 25k+3k | 86.3 | — | screen, 3 seeds |
| full_25k + LoRA 3k | 25k+3k+LoRA | 85.3 | — | screen, 3 seeds |

What carries over to the surgical plan:

- **LoRA r32 on text+vision is the only large, replicated training lever** (+14.3 at 6k, +10.6 on a
  two-seed mean). It is a recipe, not a bolt-on: adding LoRA as a 3k continuation to a 25k model
  loses 1.0 point. Train the whole short schedule with adapters active.
- **The 2.2B backbone is +8.5 on a two-seed mean** but costs 7× train time and 4× inference latency
  (191 ms mean, 1.32 s p95 vs 68 ms / 430 ms for 500M). It is not a default.
- **Horizon dominates generalist numbers** (h10 vs h50 changes the same model by 13–18 points), so
  every generalist number is a regression check, never a cross-benchmark claim.
- **The model is not architecture-limited yet; it is recipe-, data- and measurement-limited.**
  Every architecture component tested on LIBERO (planner, latent CoT, MoE routing, language FiLM,
  termination head, consensus decoding, event memory) is neutral or negative at matched budget.
  The surgical plan therefore changes the *benchmark and the data*, not the size of the model.

---

## 2. Primary benchmark: SurgVLA-Bench

Source: *SurgVLA-Bench: Towards Evaluating Vision-Language-Action Models for Laparoscopic Surgical
Robotics*, arXiv 2606.29247v1, MICCAI 2026. Code: `github.com/VCL-HNU/SurgVLA`. Dataset:
`huggingface.co/datasets/Kanden1112/surg-vla-dataset`.

### 2.1 Tasks

| ID | Level | Task | What it tests | Published best (model) |
|---|---|---|---|---|
| T1-1 | L1 Atomic | Gauze Pick | Basic grasp and lift, one object | 78 (pi0.5) |
| T1-2 | L1 Atomic | Needle Pick | Grasp a slender curved needle, orientation | **8** (pi0.5) |
| T1-3 | L1 Atomic | Electrocoagulation | Contact a red spot on the kidney | 76 (OpenVLA) |
| T2-1 | L2 Conditional | Gauze Pick + distractors | Language-conditioned target disambiguation | **36** (pi0.5) |
| T2-2 | L2 Conditional | Needle Pick + distractors | Target + orientation under clutter | **10** (pi0.5) |
| T2-3 | L2 Conditional | Vessel Clipping | Clip a marked point on a vein | 72 (OpenVLA) |
| T3-1 | L3 Composite | Pick and Place | Multi-step pick, transport, place | **56** (pi0) |
| T3-2 | L3 Composite | Hemostasis | Pick gauze, place on a bleeding point on the spleen | **2** (pi0) |

The instructions are natural language (`"pick up the gauze"`, `"pick up the needle"`, etc.), not
strict medical terminology. The benchmark therefore rewards language-conditioned target selection,
not medical vocabulary.

Released eval-script mapping: `task1`→T1-1, `task2`→T1-2, `task3`→T1-3, `task4`→T2-1/T2-2,
`task5`→T2-3, `task6`→T3-1, `task7`→T3-2. The published Level-2 model is trained on
`level_2_1`; `level_2_2` is the **detailed/contrastive instruction** variant ("pick up the gauze,
not the needle") used for the paper's prompt-informativeness analysis, not extra training data by
default.

### 2.2 Published protocol (must be matched exactly for the `per_level` track)

- **Environment:** SurRoL / PyBullet, PSM + ECM laparoscopic cameras.
- **Training:** each VLA is fine-tuned with **LoRA until convergence, separately per level** (one
  model per level, not one model across all eight tasks). Paper hardware: 4×A6000.
- **Evaluation:** **50 independent trials per task per model**.
- **Step limit:** 100 steps for Levels 1–2, 150 steps for Level 3; binary success/failure; no time
  limit.
- **Action:** 7-D RLDS action `[dx, dy, dz, drx, dry, drz, grip]`; the SurRoL environment consumes a
  5-D `[dx, dy, dz, dyaw, grip]`. The released eval scripts convert 7-D → 5-D, clip yaw to ±0.4,
  and threshold the gripper (`action[4] - 0.3`, negative → −0.5, else +0.5).
- **Observation:** 224×224 main camera; wrist image is present in the dataset, but the released
  SmolVLA eval script passes the **main image as the wrist image**. Match that for reproduction;
  treat the real wrist stream as our own ablation, clearly labelled.
- **State:** 7-D. **No depth at eval** (depth exists in the raw data only).

### 2.3 Published results (%, reported, not reproduced)

| Model | T1-1 | T1-2 | T1-3 | T2-1 | T2-2 | T2-3 | T3-1 | T3-2 | Average |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenVLA | 36 | 2 | 76 | 8 | 2 | 72 | 0 | 0 | **24.5** |
| π0 | 76 | 0 | 0 | 0 | 4 | 6 | 56 | 2 | 18.0 |
| π0.5 | 78 | 8 | 0 | 36 | 10 | 14 | 12 | 0 | 19.75 |
| SmolVLA | 0 | 8 | 0 | 0 | 0 | 10 | 0 | 0 | **2.25** |

Derived aggregates (arithmetic on the reported table, not a new result):

| Aggregate | Value | Model |
|---|---:|---|
| Best single-model average | **24.5** | OpenVLA |
| Best Level 1 mean | **38.0** | OpenVLA (36, 2, 76) |
| Best Level 2 mean | **27.3** | OpenVLA (8, 2, 72) |
| Best Level 3 mean | **29.0** | π0 (56, 2) |
| Best per-task mean (not one model) | 42.25 | per-task maxima |
| Best T1-2 Needle Pick | **8** | π0.5 |
| Best T2-1 Gauze + distractors | **36** | π0.5 |
| Best T2-2 Needle + distractors | **10** | π0.5 |
| Best T3-2 Hemostasis | **2** | π0 |

### 2.4 The scoreboard we are trying to beat

The claim is **not** "beat 42.25 on every task". It is: reproduce the SmolVLA row, then beat the
published per-level single-model bests under the same protocol, and win the hard cells where the
published best is single-digit.

| Target | Published | Our gate (hypothesis) | Stretch (hypothesis) |
|---|---:|---:|---:|
| SmolVLA row reproduced | 2.25 avg | within 6 points, T1-1 non-zero | exact task pattern |
| Beat SmolVLA row | 2.25 avg | ≥ 12.25 (+10) | ≥ 20 |
| Level 1 mean | 38.0 | **> 38.0** | ≥ 50 |
| Level 2 mean | 27.3 | **> 27.3** | ≥ 35 |
| Level 3 mean | 29.0 | **> 29.0** | ≥ 35 |
| Overall average | 24.5 | **> 24.5** | ≥ 35 |
| T1-2 Needle Pick | 8 | **> 8** | ≥ 25 |
| T2-2 Needle + distractors | 10 | **> 10** | ≥ 25 |
| T3-2 Hemostasis | 2 | **> 2** | ≥ 15 |

Why these are credible hypotheses rather than fantasy:

- The hard cells are single-digit; a competent precision/relation method does not need to solve
  surgery, only to beat a near-random baseline on one axis.
- The published models are strong generalists but were fine-tuned with generic recipes; the paper
  itself says OpenVLA "struggles with gripper closure" and all models fail needle orientation. Those
  are exactly the two mechanisms (discrete gripper head, SE(3) rotation) the plan adds.
- We are not required to beat every cell. A paper that wins T1-2, T2-2 and T3-2 while matching the
  others is a stronger surgical contribution than a paper that ties LIBERO.

What the table actually says (read before designing anything):

1. **Needle pick is the universal failure.** Best is 8%, and T2-2 with distractors is 10%. The
   needle is slender and curved; the paper attributes the failure to gripper rotation. A rotation-
   aware action head plus a gripper state head is the direct attack.
2. **Gauze with distractors is a language/relation failure.** Best is 36% (π0.5), OpenVLA 8%,
   SmolVLA 0%. The scene contains the target plus distractors; absolute object tokens cannot say
   "the gauze next to the needle". Pairwise relations and a target scorer are the direct attack.
3. **Hemostasis is a long-horizon precision failure.** Best is 2%. It requires pick → transport →
   place on a small bleeding point. Skill-boundary replanning plus a target point is the direct
   attack.
4. **No model is good across levels.** OpenVLA wins L1/L2 and scores 0 on L3; π0 wins L3 and scores
   0 on T1-3. The per-level protocol means each level is a separate model, so per-level claims are
   legitimate and the "one model for everything" claim is a separate track (§8.1).
5. **SmolVLA's T1-1 = 0 is not a perception result.** The authors report 82% on T1-1 with
   single-task training; the multi-task model reaches the object but fails to close the gripper.
   This is the strongest single piece of evidence that the gripper channel, not the vision tower,
   is the binding constraint for our backbone.

---

## 3. Secondary and supporting surgical benchmarks

### 3.1 SurgicAI (secondary; handover/precision)

Source: *SurgicAI: A Hierarchical Platform for Fine-Grained Surgical Policy Learning and
Benchmarking*, arXiv 2406.13865v3. Code: `github.com/surgical-robotics-ai/SurgicAI` (MIT).
AMBF + ROS Noetic + Python 3.8 + d3rlpy. Five low-level tasks: **Grasping, Placing, Inserting,
Handoff, Pullout**.

Published success rates (reported, not reproduced):

| Method | Grasp | Place | Insert | **Handoff** | Pullout |
|---|---:|---:|---:|---:|---:|
| BC | 0.96 | 1.00 | 0.97 | **0.83** | 0.92 |
| TD3+HER+BC (sparse RL + BC) | 0.96 | 0.97 | 0.91 | **0.98** | 1.00 |
| PPO dense | 0.22 | / | / | 0.20 | 0.40 |
| TD3+HER sparse | 0.11 | 0.15 | 0.05 | 0.12 | 0.15 |
| Hierarchical (approach → subtask) | / | 0.88 | 0.72 | **0.60** | 0.52 |
| R3M front / back (handoff) | / | / | / | **0.80 / 0.98** | / |

Role: the only published benchmark with an explicit **Handoff** subtask and an image-based
representation-learning table (R3M/CLIP/ImageNet/RandomNet × front/back cameras). The VLA target is
a single end-to-end policy that beats **BC 0.83** and **hierarchical 0.60** on handoff without
per-subtask controllers. Matching **0.98** (TD3+HER+BC) is not required: that method uses RL, state,
and task-specific reward, so a matched comparison is not available unless we run the same protocol.
Do not claim to beat it from a different observation/action setup.

Cost: heavy (ROS Noetic + AMBF). Gate: install and run the BC baseline first; if the environment
does not reproduce, drop SurgicAI to "future work" and keep SurgVLA-Bench as the only surgical
result. Do not let a ROS install block the primary table.

### 3.2 ORBIT-Surgical (stretch; explicit handover)

Source: *ORBIT-Surgical: An Open-Simulation Framework for Learning Surgical Augmented Dexterity*,
arXiv 2404.16027. Isaac Sim / Isaac Lab; NOASSERTION licence (verify before use). 14 tasks,
state-based RL and BC, synthetic needle segmentation, sim-to-real on dVRK.

Published (reported, not reproduced):

- Needle Handover: **single BC policy 0%** over 1,000 long-horizon trajectories; **staged BC 40%**
  over 10 trials in simulation (Lift, Handover, Reach sub-policies chained).
- Suture Needle Lift: RL policy **50%** sim-to-real over 20 trials.
- Vectorised image rendering was still under development, so the released benchmark is primarily
  state-based. It is **not** a released image-VLA benchmark.

Role: the cleanest explicit handover task and the best external sanity check for the skill/scheduling
story. Do not make it the primary benchmark: the observation is not the VLA setting, the install is
Isaac Sim (likely too heavy for a single 20 GiB GPU), and the published bar (40%) is a staged BC result,
not a VLA result. If it runs, report it as "our protocol" with the observation type stated.

### 3.3 SutureBot and Open-H-Embodiment (pretraining / offline only)

| Dataset | Scale | Licence | Published reference | Our use |
|---|---|---|---|---|
| SutureBot | 1,890 real dVRK demos (628 pickup, 310 throw, 952 knot) | CC-BY-4.0 | ACT: 9/10 pickup, 8/10 throw, 4/10 pull, 9/10 knot, 1.5 mm insertion, 3/10 end-to-end; π0: 1.9 mm, 0/10 end-to-end | Offline action L1, needle-pose error, phase transfer; **no success claim** |
| Open-H-Embodiment | 4.5 TB, 780 h, 125,815 episodes, 20 platforms | CC-BY-4.0 | GR00T-H: 25% end-to-end suturing, 64% average over 29 subtasks | Optional pretraining/initialisation; offline metrics; **not comparable** |

There is no dVRK in this lab. Any sentence that implies online SutureBot or Open-H success is
forbidden. These datasets can support a pretraining ablation (does surgical pretraining improve
SurgVLA-Bench?) and an offline precision table (action L1, needle pose error on held-out
demonstrations). That is a legitimate secondary result, not a headline.

### 3.4 Reported references we never compare against

| System | Reported result | Why it is not a comparison |
|---|---|---|
| SRT-H | 100% on 8 unseen ex vivo gallbladders | Real tissue, hierarchical language-conditioned system, different task and protocol |
| RoboNurse-VLA | 100% static / 95% dynamic handover | Real robot, nurse-assist setting |
| SharpSurg | Instrument handling | Different task suite |
| TDHD | Real surgical VLA success 55→60 (needle), 55→80 (tissue) | Different data and evaluation |
| GR00T-H | 25% end-to-end suturing, 64% over 29 subtasks | Different embodiment and benchmark |

Cite them as context. Never put them in the same table as a SurgVLA-Bench number.

---

## 4. Caveats and the definite fix for each

**S1 — Licence (blocking).** The SurgVLA-Bench repository has **no declared licence**; the HF
dataset has no licence card and is not gated. With no licence, the permitted scope is unclear:
do not assume training, redistribution or derivative-weight release is allowed. *Fix:* email the
authors for written permission covering research use, derivative weights, and publication; record
the reply in `docs/baselines.md`. In parallel, prepare the **MIT SurRoL regeneration** of the eight
tasks using the released task code and the SurRoL assets. Do not publish weights until one route is
closed.

**S2 — The harness has not reproduced a published row.** No SurgVLA-Bench baseline has been run
here. *Fix:* Gate S0 (§10): install SurRoL, run a scripted/oracle rollout on all eight tasks
(≥90% success), then train SmolVLA per level and reproduce its published row. A near-zero row is a
weak harness test; the oracle is the strong one. If a published positive checkpoint is available,
reproduce one positive cell (e.g. OpenVLA T1-3 76%) as an additional check.

**S3 — 50 trials is a noisy decision rule.** At p ≈ 0.5, 50 trials give a 95% Wilson interval of
roughly ±14 points; a 10-point difference is about 1.4 SE. The published table's large gaps
(76 vs 0) are real; its small gaps are not. *Fix:* use paired trials with common initial states and
seeds across arms, report Wilson intervals, and use McNemar on the paired outcomes. Do not promote
an arm on a 50-trial difference below ~12 points unless it is paired and consistent across seeds.
This is the surgical analogue of the generalist "screen vs canonical" rule, and it is stricter
because there are only 50 trials.

**S4 — Per-level and all-task training are different questions.** The published protocol trains
one model per level and evaluates within that level. A single model across all eight tasks is a
harder, more interesting claim but is **not** comparable to the published table. *Fix:* two
explicit tracks (§8.1): `per_level` (headline, matches the published protocol) and `all_tasks`
(single model; compare only to our own `per_level` and `all_tasks` baselines). Every table states
its track.

**S5 — 800 demonstrations is small.** 300 episodes per level (Level 3: 200), ~40k frames total.
Full fine-tuning will overfit; the generalist evidence says LoRA is the right adaptation. *Fix:*
LoRA r32 only for the primary runs; no full unfreeze; per-level models; augment conservatively;
report train/val action loss but promote on success only.

**S6 — Perception is off-the-shelf and tuned for tabletop.** Frozen SAM3 + DINOv2 + Depth Anything
sees blood, specular highlights, thin instruments and occlusion poorly. *Fix:* the same as the
generalist plan: add the wrist stream, confidence-gated fallback to grid tokens, and evaluate a
perception-degradation stress axis (our protocol) before claiming surgical robustness. If object
tokens are the failure, the relation/scorer arms are invalid and the paper reports that.

**S7 — The 7-D → 5-D adapter is benchmark glue.** The model outputs 7-D
`[dx,dy,dz,da,db,dc,grip]`; SurRoL consumes 5-D `[dx,dy,dz,dyaw,grip]`. The released adapter is:
`delta_pos = [dx,dy,dz] / 0.01 / scaling`; `delta_yaw = dc`; normalise `delta_pos` by its max
absolute value if >1; clip yaw to ±0.4; return `[delta_pos, delta_yaw, grip]`. The eval script then
maps the gripper with `g = grip - 0.3`, `g = -0.5 if g < 0 else +0.5`. The adapter must be identical
for every arm and baseline, live in `scripts/eval_surgvla.py` (not in the model), and be unit-tested
against the oracle. It is an action-space interface, not a benchmark-specific controller, so it does
not violate the "everything inside the model" constraint.

**S8 — Compute is one 20 GiB GPU (RTX A4500), not four A6000s.** 500M LoRA is 2.9 s/step; 30k steps is ~24 h;
a full 8-task, 50-trial evaluation is ~0.5–1 GPU-day with the released per-step inference loop.
*Fix:* stage: 6k screens on Level 1, 12k arms, 30k only for the finalist; evaluate one level at a
time; cache the VLM prefix where the protocol allows it (labelled); governor < 90%; checkpoint GC
before every job.

**S9 — The benchmark ceiling is low, so a small absolute gain can be a large relative gain.** 2% →
10% on T3-2 is +8 points absolute but 5× relative; 8% → 20% on T1-2 is +12 points. *Fix:* report
both absolute points and the paired interval; never report only a ratio. A 2% cell needs more than
50 trials to distinguish 2 from 10; if the finalist lands there, increase to 100 trials and say so
(labelled "our protocol, 100 trials").

**S10 — No physical dVRK.** SutureBot and Open-H cannot be evaluated online. *Fix:* offline metrics
only; state the limitation in the paper; do not use sim-to-real language.

**S11 — The published table reports no training seeds.** One model per cell, no seed spread. *Fix:*
3 seeds for any default change, 2 for arms, and report the spread. If compute forces one seed, say
so and do not claim a small difference.

**S12 — The wrist image is a protocol trap.** The released eval script passes the main image as the
wrist image. *Fix:* reproduce with that setting first (it is the published protocol); then run a
labelled "real wrist" ablation on our own protocol. Do not mix the two in one table.

**S13 — Action normalisation and state ordering are the usual silent killers.** The dataset is
7-D RLDS; SurRoL's state is 7-D but the action is 5-D; the eval script's `convert_7d_to_5d` and
gripper mapping are the reference. *Fix:* write a schema test that round-trips a demonstration
through the adapter and compares the resulting trajectory to the recorded one; log the first/last
10 actions for one episode; verify image orientation (the eval script converts RGB→BGR) before
training.

**S14 — Success predicates differ by task.** Each SurRoL task defines its own `eval_success` with
position/yaw/gripper tolerances. *Fix:* use the released predicates unchanged; run the oracle to
confirm each predicate fires; do not tune tolerances after seeing results.

---

## 5. What is closed (do not rebuild)

Planner v2/v3 (anticipation, hindsight sub-goals, indicators), latent CoT, upcycled MoE routing,
language FiLM, termination head as a controller, consensus decoding, event-keyed memory,
augmentation as a *continuation*, language-contrastive hinge on clean Spatial, deeper VLM (32
layers), 2.2B as default. Each has a measured generalist arm in `evolution/ledger.md` and a kill
reason. Re-open only with a new mechanism and a pre-registered prediction, never as "more capacity".

Also closed as a strategy: **an external skill library, a VLM checker at test time, or a
benchmark-specific controller.** The constraint in `docs/proposal_self_derived_skill_graph.md` §6
still binds. The only exception is the action-space adapter (S7), which is an interface, not a
policy.

---

## 6. Target architecture v4 — "SurgicalVLA-T" (target-conditioned, relation-invariant)

### 6.1 Overview

```
 front img ─┐
 wrist img ─┤ SigLIP (LoRA r32) ─┐
 instr ─────┤                    ├─ VLM prefix ──┬─► skill readout (CE, sg)  ─► boundary / horizon
 state ─────┘                    │               ├─► target scorer (CE, sg)  ─► which candidate
                                 │               └─► target head (L1+geo, sg) ─► 9-D target pose
 objects ──► relation encoder ───┘                        │
   (K=6 + eef, pairwise, canonical order)                 ▼
                                               target token (GT in train, predicted at test)
                                                           │
 action expert (flow matching) ◄── prefix + relation + target tokens
         │
         ├─ SE(3) chunk: Δposition (3) + Δrotation 6-D (6) + gripper logit (1)
         ├─ gripper hysteresis (min dwell)
         └─ orientation cone guard (optional, fitted on train only)
```

Everything is inside one model, one config, one checkpoint. Skills and targets are *readouts of the
same prefix* and *tokens of the same prefix*; there is no second policy. The laparoscope is one
camera; the wrist stream is optional and ablated (S12).

### 6.2 Backbone and recipe (lock before architecture)

| Choice | Value | Evidence |
|---|---|---|
| VLM | SmolVLM2-500M-Video-Instruct, 16 layers | best measured generalist result per cost |
| Adaptation | LoRA r32, alpha 32, text+vision, FP32 master weights | +14.3 at 6k on LIBERO-Spatial |
| Action head | flow matching, 10 denoising steps, chunk 50, execute 10 | 20 steps no gain; horizon gain |
| BF16 compute, FP32 master | on | bf16-only runs were invalid |
| EMA | 0.999 | untested, cheap, expected to cut seed spread |
| Batch | 32 effective (micro 8 × 4) | fits 20 GiB |
| Steps | 6k screens, 12k arms, 30k finalists | cost; learning curve |
| Seeds | 3 for defaults, 2 for arms | S11 |
| Escalation | 2.2B only if 0.5B cannot beat 38.0 on Level 1 | latency and 7× cost |

**New recipe arm that must run before architecture: L1 chunk regression vs flow matching at
matched budget.** OpenVLA-OFT reaches 97.1 on LIBERO with continuous L1 action chunks; flow matching
is not the only option. This is a one-factor arm, 6k steps, 2 seeds. If L1 wins by ≥3 points on
Level 1, it becomes the base and everything else is re-based on it.

### 6.3 Relation-invariant object grounding (answers T2-1/T2-2)

Replace the current 4 absolute-pose tokens with:

1. **K = 6 candidates + end effector**, each with a learned instance embedding, mask-pooled DINOv2
   feature, centroid/depth/size, and a confidence.
2. **Pairwise relation block** for every ordered pair (i, j): Δposition in the end-effector frame,
   distance, unit direction, relative depth, relative size, and a coarse
   "left/right/above/below" sign vector. Projected with a zero-initialised MLP and added to the
   token, so at step 0 the model is exactly the current model.
3. **Canonical ordering** by (distance to gripper, then depth, then x) with a stable tie-break, plus
   **slot-shuffle augmentation** during training, so slot identity carries no information. The
   permutation probe must go to ≈0.
4. **Target scorer**: cross-attention from instruction tokens to candidate tokens → softmax over K.
   Supervision is the **grasp-event pseudo-label**: at the first gripper-close event of each
   demonstration, the candidate whose projected centroid is nearest the end effector is the target.
   No human labels. Report top-1 accuracy against simulator state on a validation sample
   (diagnostic only).

Why this should move T2: the T2 scenes contain distractors, and the instruction selects one. The
published best on T2-1 is 36 and on T2-2 is 10; absolute tokens cannot express "the gauze left of
the needle", a pairwise term can.

### 6.4 Skill head — in-model, label-free (answers T3-1/T3-2)

A 6-way classifier on the stop-gradient pooled prefix:

`reach, grasp, transport, align/insert, release, retract`

Labels are pseudo-labels from the demonstrations, computed once and cached: gripper open/close
events + end-effector speed minima + orientation-change peaks (the same `phase_boundaries` logic
already in `pseudolabels/`). No text, no human annotation, no benchmark-specific taxonomy.

Two uses, both inside the sampler:

- **Boundary replanning.** When the predicted skill changes for two consecutive chunks (debounce,
  as in SkilledVLA), discard the remaining chunk and recompute the prefix. This breaks the
  open-loop continuation that produces the re-grasp loop and the hemostasis timeout.
- **Horizon selection.** Per-skill median duration measured on the training split sets the number
  of actions executed from the chunk (clipped to [5, 20]). This is the label-free version of
  adaptive chunking and is benchmark-agnostic.

Stop-gradient means the head cannot damage the action policy; it is a readout plus a scheduling
signal. The measured generalist failures were scheduling failures, not representation failures, so
this is the right place to intervene.

Optional (separate arm, not bundled): a differentiable **skill token** appended to the prefix, so
the expert can condition on the phase. This is the only part that touches the backbone, and it is
an ablation, because phase conditioning has failed twice on LIBERO.

### 6.5 Target head and target-conditioned flow matching (answers T1-2/T2-3/T3-2)

A 9-D head on the pooled prefix (+ selected candidate token): relative target position (3),
target rotation as 6-D (6). Supervised by the demonstration's end-effector pose at the next
keyframe (grasp event or contact), expressed relative to the current pose — no external labels.

At **training** time the target token is built from the ground-truth keyframe pose with noise and
10% dropout (scheduled sampling). At **inference** it is built from the head's prediction, blended
with the selected candidate's measured pose when the scorer is confident and the head is not.
The token is appended to the prefix before denoising; it costs no extra VLM pass.

Why this is more than SkilledVLA: SkilledVLA predicts the target to parameterise a *classical*
skill. Here the prediction is fed back into the *same* flow head as a geometric condition, so the
policy learns an explicit intermediate representation ("where the goal is") instead of recovering
it implicitly from 50-step action statistics. That is the mechanism aimed at millimetre/degree
precision — exactly what needle pick, clipping and hemostasis need. It also gives a free
interpretability and safety signal: if the predicted target jumps by more than a threshold between
chunks, the sampler can hold instead of moving.

Ablations that must separate the claims: (i) head as auxiliary loss only, (ii) head + test-time
feedback (TCFM), (iii) head + feedback + scorer selection. If (ii) does not beat (i) by ≥2 points
on the precision metrics, the feedback claim is dead and the head stays a diagnostic.

### 6.6 Action parameterisation, gripper and orientation (answers T1-1/T1-2/T3-2)

- **SE(3) chunk.** Predict Δposition (3) and Δrotation as 6-D (6) per step; integrate rotations on
  SO(3) with the existing `rotation_6d_to_matrix` / geodesic utilities. Loss = L1 position +
  geodesic rotation (weight 1.0), the analytic prior that a rotation error is angular, not
  Euclidean. This is free at inference (one `so3_exp` per step) and directly targets the published
  needle-orientation failure.
- **Discrete gripper channel.** One logit per step, BCE loss, threshold + hysteresis (minimum dwell
  6 steps before a state change; inference-only first, then trained). Targets SmolVLA's published
  0% on T1-1 despite reaching the gauze under single-task training.
- **Orientation cone guard.** The existing `boundary.py` cone, fitted on training episodes only,
  applied as a projection at inference. It was neutral on LIBERO-Spatial; keep it because the
  surgical safety argument needs it, and report it as a constraint, not a performance claim.
- **No force/contact model.** There is no force sensing in the data; do not fake one. Contact is
  inferred only through the gripper logit and the stall head.

### 6.7 Execution: adaptive horizon and stall abort

- Execute 5–20 steps per chunk, set by the skill's training duration (§6.4).
- Recompute the prefix when: skill changes (debounced), predicted target jumps, gripper state
  changes, or the progress head stalls.
- **Progress/stall head**: scalar in [0,1] per chunk, supervised by demonstration time fraction.
  Used only to trigger a re-plan or an abort after N stalled chunks. It is not a controller and
  does not gate the action loss (the termination head failed as a controller; this is a scheduler).
- Keep the VLM prefix KV cache across chunk steps; only the action expert re-runs. This keeps p95
  latency bounded.

### 6.8 Losses

```
L = L_flow(actions)                                  # SE(3)-parameterised, gripper BCE added
  + w_skill  * CE(skill | sg(prefix))                # stop-grad
  + w_target * (L1(pos) + geodesic(rot)) | sg(prefix)  # stop-grad
  + w_scorer * CE(candidate | instruction, sg(candidates))
  + w_prog   * BCE(progress | sg(prefix))
  + w_grip   * BCE(gripper | flow head)              # part of L_flow
```

Starting weights: `w_skill=0.1`, `w_target=0.2`, `w_scorer=0.1`, `w_prog=0.05`, ramped linearly
over the first 2k steps so the flow loss is not drowned early. Every weight is a config field.

### 6.9 Config surface (all default off; each is one ablation arm)

```yaml
smolvla_moe:
  relation_tokens: true          # pairwise relation block + canonical order
  relation_dim: 64
  obj_candidates: 6
  obj_order_invariant: true      # shuffle slots in training
  target_scorer: true
  target_scorer_weight: 0.1
  skill_head: true
  skill_names: [reach, grasp, transport, align, release, retract]
  skill_loss_weight: 0.1
  skill_boundary_replan: true
  skill_token: false             # ablation only
  target_head: true
  target_loss_weight: 0.2
  target_feedback: "pred"        # none | gt | pred  (TCFM when pred)
  target_feedback_dropout: 0.1
  action_frame: "se3"            # eef | se3
  gripper_head: true
  gripper_hysteresis: 6
  adaptive_horizon: true
  stall_abort: 3
  state_dropout: 0.15            # stress-axis arm
  action_head: "flow"            # flow | l1 (recipe arm)
  wrist_stream: "main"           # main (published protocol) | real (our ablation)
```

New files: `modules/relations.py`, `modules/target_head.py` (or extend `aux_heads.py`),
`modules/se3.py` (or extend `orientation.py`), `modules/skill_head.py`; edits in
`modules/object_encoder.py` (relations, ordering, K), `modules/modeling_smolvla_moe.py` (heads,
losses, sampler feedback, adaptive horizon), `modules/configuration_smolvla_moe.py` (flags),
`training/augment.py` (state dropout), `configs/ablations/arms.yaml` (arms). Unit tests in
`tests/test_v4_modules.py`: permutation invariance, SE(3) round-trip, hysteresis dwell, target
feedback shapes, stop-gradient (head gradient does not reach the VLM), 7-D→5-D adapter round-trip.

---

## 7. Novelty and how to prove it

Claimed contributions, in the order a reviewer will check them:

1. **Target-conditioned flow matching (TCFM).** A single VLA predicts an explicit 9-D target and
   feeds it back as a geometric condition on its own action head, trained label-free with scheduled
   sampling. *Novelty vs SkilledVLA:* they predict targets for an external classical skill; this
   closes the loop inside the policy. *Proof:* A4 vs A3 (feedback on/off) on T1-2/T2-3/T3-2
   precision (position mm, rotation deg).
2. **Relation-invariant object grounding with a grasp-derived scorer.** Pairwise geometry, canonical
   order, permutation training, and a scorer supervised only by the first gripper-close event.
   *Proof:* A1/A2 vs A0 on T2-1/T2-2, permutation probe ≈0, plus a language-swap probe to show the
   scorer actually uses the instruction.
3. **In-model skill scheduling without an external skill library.** Stop-gradient skill readout
   drives boundary replanning and horizon selection. *Proof:* A3 vs A0 on T3-1/T3-2 and re-grasp
   rate.
4. **SE(3)-consistent action chunks + gripper hysteresis** as analytic priors inside a flow policy.
   *Proof:* A5/A6 vs A0 on T1-2/T2-2 rotation error and T1-1 success.

What is *not* claimed: SOTA on LIBERO average (saturated), a new pretraining corpus, a new
simulator, label-free learning of object poses from raw pixels (perception is frozen and
off-the-shelf), or any real-robot/handover result without a benchmark run.

### 7.1 Ablation matrix

Each row is one arm. Train at 12k steps, 2 seeds, on the level that owns the metric; evaluate 50
trials/task as published. Promote the top two to 30k × 3 seeds. A1/A2/A5/A6 vs A0; A3 vs A0; A4 vs
A3 (the feedback claim is on/off at fixed head, so it must not be measured against A0); A7 is only
meaningful on the stress axes and is not screened on the clean benchmark; A8 vs A0.

| Arm | Change | Level / metric | Kill rule |
|---|---|---|---|
| A0 | Per-level LoRA r32 recipe (control) | L1/L2/L3 success | — |
| A1 | + relation tokens, canonical order | T2-1/T2-2 mean; permutation probe | < +5 pts or probe > 2 pts |
| A2 | + target scorer (CE) | target top-1; T2-1/T2-2 | < +3 pts |
| A3 | + skill head + boundary replan + adaptive horizon | T3-1/T3-2; re-grasp rate | re-grasp down < 20% |
| A4 | A3 + target head + TCFM feedback | T1-2/T2-3/T3-2 pos (mm), rot (deg) | < +2 pts success or no precision gain |
| A5 | + SE(3) action parameterisation | T1-2/T2-2 rot error, success | < +2 pts on T1-2 |
| A6 | + gripper head + hysteresis | T1-1/T1-2 success, chatter | < 20% re-grasp reduction |
| A7 | + state dropout + photometric aug | our stress axes (camera, light, background) | < +5 pts on the axis |
| A8 | L1 head instead of flow | all levels | < +3 pts → keep flow |

Single-factor arms only; no bundles. The `s_v3` bundle is the cautionary tale: −3.3 with no
attribution.

---

## 8. Tracks, protocol and statistics

### 8.1 Two tracks, always labelled

- **`per_level`**: one model per level (L1, L2, L3), trained on that level's data, evaluated on that
  level's tasks. This is the published protocol and the **only** track that may be compared to the
  published table.
- **`all_tasks`**: one model on all eight tasks, evaluated per task. This is the more interesting
  engineering result but has no published baseline. Compare only to our own `per_level` and
  `all_tasks` controls.

Never present an `all_tasks` number as a `per_level` number, or vice versa.

### 8.2 Evaluation protocol

- 50 trials per task, 100 steps (L1–L2), 150 steps (L3), binary success, released predicates (S14).
- Common random initial states and trial order across arms; record the trial seed list in the run
  manifest.
- Report per-task success with 95% Wilson intervals, the per-level mean, and the overall mean.
- Paired McNemar exact test against the control on the same trial set; report the disagreement rate.
- For any default change: 3 training seeds; for an arm: 2 seeds. Report mean and spread.
- Always report: track (`per_level`/`all_tasks`), level, steps, training seeds, trial seeds,
  simulator commit, wrist-stream setting (`main`/`real`), action adapter version, latency
  (mean/p95), and whether the number is reproduced or reported.

### 8.3 Probes that decide the story

1. **Language-use probe.** Correct instruction vs blank vs wrong-task instruction on T2-1/T2-2.
   If success does not move, the benchmark cannot reward grounding and the relation work is
   reframed as a layout/clutter robustness method (our protocol).
2. **Permutation probe.** Shuffle object slots at test time. Target: drop ≈0 (currently −6.3 on
   LIBERO).
3. **Zeroing probes.** Zero object tokens, orientation, target token, skill token. These measure
   dependence, not benefit. Report them as such.
4. **Cross-level transfer.** Train on L1, evaluate on L2 without fine-tuning (the paper does this
   for OpenVLA and π0.5). This is the cleanest generalization probe and the best evidence that the
   model learned a transferable target/relation representation rather than eight task policies.
5. **Instruction paraphrase.** "lift" for "pick up", "contact" for "touch" (the paper does this).
   Report the drop; do not tune on it.
6. **Stress axes (our protocol).** Camera pose, lighting, background, distractor count, occlusion.
   These are not part of the published table; label them "our protocol" and never compare to the
   published numbers.

### 8.4 Statistics that fit 50 trials

- Wilson interval per cell; paired bootstrap over trials for a difference; McNemar exact for the
  paired win/loss table.
- A cell at 0/50 and a cell at 3/50 are not distinguishable; do not rank them.
- A 10-point difference at 50 trials is ~1.4 SE. The promotion threshold is **12 points paired** or
  a consistent sign across 3 seeds, whichever is stronger.
- If a cell is below 5%, increase to 100 trials for the finalist and label the protocol change.

---

## 9. Data

### 9.1 Primary dataset: SurgVLA-Bench

Audited from the HF tree and the RLDS `features.json` / `dataset_info.json`:

| Property | Value |
|---|---|
| Size | ~11.6 GB (4 RLDS datasets + LeRobot + raw data) |
| Formats | RLDS (`RLDS_data/level_1`, `level_2_1`, `level_2_2`, `level_3`), LeRobot (`lerobot/level_1`, `level_21`, `level_22`, `level_3`), raw |
| Episodes | 300 (L1), 300 (L2-1), 300 (L2-2), 200 (L3); 4 shards × 75 for L1/L2, 8 × 25 for L3 |
| Dataset variants | `level_1` = L1; `level_2_1` = L2 simple instructions (published L2 model); `level_2_2` = L2 contrastive instructions ("gauze, not needle"; prompt-ablation only); `level_3` = L3 |
| Frames | ~40,000 total (paper) |
| Main image | 224×224×3 uint8 PNG |
| Wrist image | 224×224×3 uint8 PNG; **not used by the released SmolVLA eval** (S12) |
| State | 7-D float32 |
| Action | 7-D float32 `[dx,dy,dz,drx,dry,drz,grip]` |
| Language | `language_instruction` text + 512-D `language_embedding` per step |
| Extras | depth in raw data; `is_first`, `is_last`, `is_terminal`, `discount`, `reward` |
| Licence | **none declared** (code and dataset) — S1 |

Audit steps before training (Appendix C): verify episode/shard counts, decode one episode per
level, check instruction strings per level, confirm action/state ranges and units, checksum all
files, and compare a replayed action sequence to the recorded state trajectory through the 7-D→5-D
adapter. Record the audit in `docs/baselines.md`.

### 9.2 Supporting data

| Dataset | Size | Role | Licence | Status |
|---|---|---|---|---|
| SurRoL | simulator + assets | MIT fallback for regeneration | MIT | available |
| SurgicAI | AMBF/ROS tasks + demos | secondary handover | MIT | not installed |
| ORBIT-Surgical | Isaac Sim tasks | stretch handover | NOASSERTION — verify | not installed |
| SutureBot | 1,890 dVRK demos | offline precision / pretraining | CC-BY-4.0 | not downloaded |
| Open-H-Embodiment | 4.5 TB, 780 h | optional pretraining | CC-BY-4.0 | not downloaded |
| JIGSAWS / ImitateCholec / SurgTAP-3D / Hamlyn | video/kinematics | perception/phase pretraining only | verify per source | optional |

Rules: no dataset enters training before its licence and action/observation schema are checked and
written into `docs/baselines.md`; no cross-embodiment mixing without a documented action-space
adapter; no dataset number appears in the paper without a reproducible download and a checksum.

---

## 10. Experiment order, budget and gates

Assumes the measured costs: 500M LoRA 2.9 s/step, 500M dense 0.95 s/step, 2.2B 6.8 s/step,
68 ms mean / 430 ms p95 inference (LIBERO input size). One job at a time; governor < 90%; storage
budget checked before every job.

### Phase 0 — validity (≈4 GPU-days)

| # | Run | Cost | Gate |
|---|---|---|---|
| 0.1 | Install SurRoL + SurgVLA eval env (OSMesa), run a scripted/oracle rollout on all 8 tasks | 1 d | **G-S0a**: oracle ≥90% on every task |
| 0.2 | Audit the 11.6 GB dataset: schema, episodes, instructions, checksums, adapter round-trip | 0.5 d | **G-S0b**: audit passes |
| 0.3 | Train SmolVLA per level, 6k LoRA r32, seed 0; evaluate 50 trials/task | 2 d | **G-S0c**: reproduce the published SmolVLA row |
| 0.4 | Language-use probe on T2-1/T2-2 (correct/blank/wrong) | 0.5 d | decides the grounding story |

Stop after Phase 0 and write `analysis/reports/gate_s0.md`. No architecture work before it exists.

**G-S0c decision rule.** The published SmolVLA row is 0/8/0/0/0/10/0/0. A reproduction is accepted
if the overall average is within 6 points and the two non-zero cells (T1-2, T2-3) are non-zero.
A near-zero reproduction is weak evidence; the oracle (G-S0a) is the strong harness test. If a
published positive checkpoint is available, reproduce one positive cell as an additional check.
If G-S0c fails, do **not** tune the architecture; fix the adapter, the image orientation, the
state/action normalisation, and the success predicate first.

### Phase 1 — matched baseline and recipe lock (≈6 GPU-days)

1. Per-level LoRA r32, 12k, seed 0, all three levels; evaluate 50 trials/task. This is the
   `per_level` control (A0).
2. L1-vs-flow action-head arm, 6k, 2 seeds, Level 1.
3. LoRA rank 16/64 and LR arms, 6k, 2 seeds, Level 1.
4. EMA on/off, 6k, 2 seeds, Level 1.

**G-S1:** the winning recipe beats the A0 control by ≥3 points on Level 1 with 3 seeds and a paired
CI above zero, or the recipe is frozen at A0 and architecture is evaluated as an add-on.

### Phase 2 — architecture (≈10 GPU-days)

A1, A2, A3, A5, A6 at 12k, 2 seeds, on the level that owns the metric, then A4 (TCFM) at 12k,
2 seeds, then the combined winner at 30k, 3 seeds. Single-factor arms only.

**G-S2a (grounding):** T2-1/T2-2 mean +5 points and permutation probe ≤2 points.
**G-S2b (behaviour):** re-grasp failures down by ⅓ and T3-1/T3-2 success +2.
**G-S2c (precision):** T1-2 > 8 and T3-2 > 2 with 2 seeds; A4 must beat A3 by ≥2 points on
position/rotation error, or the TCFM claim dies.

### Phase 3 — claim (≈8 GPU-days)

Finalist at 30k, 3 seeds, all three levels; 50 trials/task; `per_level` and `all_tasks`; cross-level
transfer L1→L2; paraphrase probe; stress axes; latency.

**G-S3:** the finalist beats the published per-level bests (38.0 / 27.3 / 29.0) or the overall
single-model best (24.5) with a paired interval above the baseline, under the reproduced protocol.
If it only beats the SmolVLA row (2.25), the paper claims Tier B, not SOTA.

### Phase 4 — optional surgical handover (≈8 GPU-days, conditional)

SurgicAI install + BC reproduction + VLA handoff (5 d); ORBIT only if Isaac Sim fits and the
primary is done (3 d); SutureBot/Open-H offline metrics (2 d).

**G-S4:** handoff > BC 0.83 and > hierarchical 0.60 under a matched observation/action protocol,
or the surgical chapter reports the primary benchmark only and handover as future work.

### Kill / promote rules

- 50 trials ranks; 100 trials or 3 seeds decides a small difference. Never kill an arm from a
  50-trial screen; re-open any kill within 2 SE once at 100 trials.
- Any arm within 2 SE of the control is a tie, not a win.
- No promotion on val loss; success is the only promotion criterion.
- A head that does not change test-time behaviour is a diagnostic, not a contribution.
- Stop an arm at 12k if the screen is >5 points below control (cost control), but re-open once at
  100 trials if it is within 2 SE.
- Do not start Phase 2 before `gate_s0.md` exists; do not start A4 before A3 has a verdict.

---

## 11. Claim tiers

| Tier | Wording | Precondition |
|---|---|---|
| 0 | "The harness is valid" | Oracle ≥90% on all tasks; SmolVLA row reproduced; audit passed |
| A | "Matches the published SmolVLA row on SurgVLA-Bench" | G-S0c, 3 seeds |
| B | "Improves on SmolVLA by X points on task/level Y" | Matched `per_level`, paired interval above zero |
| C | "Competitive with the published models under the matched protocol" | Beat ≥1 published per-level best with 3 seeds |
| D | "State of the art on SurgVLA-Bench in its size class" | Beat the best published single-model average/per-level with 3 seeds and a reproduced positive baseline |

No tier without the matrix. D is only available on SurgVLA-Bench (and only after reproducing a
published positive row), not on LIBERO, not on VLABench, and never on SRT-H/RoboNurse/GR00T-H.

All external numbers in this document are reported, not reproduced, until Appendix B says
otherwise.

---

## 12. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| SurgVLA licence blocks publication/release | high | written permission; MIT SurRoL regeneration fallback; no weight release until closed |
| Harness/protocol mismatch (adapter, wrist image, predicates) | high | oracle + SmolVLA reproduction before architecture; schema tests |
| 50-trial noise hides a real gain | high | paired trials, Wilson/McNemar, 3 seeds for defaults, 100 trials for small cells |
| Compute/storage | high | staged gates, 6k/12k screens, one job, GC, governor |
| Tiny data overfits | medium-high | LoRA only, per-level models, conservative augmentation |
| Object tokens fail on surgical images | medium-high | wrist stream, confidence-gated fallback, perception stress axis; report if it fails |
| TCFM compounds errors | medium | scheduled sampling, confidence gate, blend with measured candidate, A4 kill rule |
| Skill head is another dead readout | medium | it changes scheduling, not just loss; kill if re-grasp rate does not fall |
| SurgicAI/ORBIT install blocks progress | medium | time-box to 2 days; drop to future work |
| Benchmark overfitting | medium | cross-level transfer, paraphrase, permutation/language probes, stress axes |
| No dVRK | certain | offline metrics only; no sim-to-real language |

---

## 13. Decisions that stay with the author

1. **Licence route:** pursue written permission, or regenerate the eight tasks on MIT SurRoL?
   (The second is slower but unblocks release.)
2. **Release policy:** publish code only, or code + weights? Weights trained on an unlicensed
   dataset are the risk.
3. **Headline track:** `per_level` (comparable to the published table) or `all_tasks` (single
   model, no published baseline)?
4. **Backbone:** stay at 0.5B unless it cannot beat 38.0 on Level 1, or spend the 7× cost on 2.2B?
5. **L1 action head:** allowed to replace flow matching if it wins (it changes the method's
   identity)?
6. **SurgicAI:** is a second heavy install worth it for one handoff table, or is the primary
   benchmark enough?
7. **Deadline and GPU-days actually available;** the full path is ~35–45 GPU-days.

---

## 14. Immediate next ten actions

1. Email the SurgVLA authors for written permission; record the reply; open the SurRoL
   regeneration fallback in parallel.
2. Install SurRoL + the SurgVLA eval environment (OSMesa); run the oracle on T1-1.
3. Extend the oracle to all eight tasks; write the success-predicate checklist.
4. Download and audit the 11.6 GB dataset (episodes, instructions, schema, checksums).
5. Implement `scripts/eval_surgvla.py` with the 7-D→5-D adapter and the released gripper/yaw rules;
   unit-test the round-trip.
6. Train SmolVLA per level, 6k LoRA r32, seed 0; evaluate 50 trials/task; write `gate_s0.md`.
7. Run the language-use probe on T2-1/T2-2.
8. Implement `modules/relations.py` + canonical ordering + permutation test; unit-test invariance.
9. Implement the grasp-event target scorer and measure top-1 against simulator state on a sample.
10. Implement the skill head + boundary replanning + adaptive horizon behind config flags, default
    off; then SE(3) + gripper, then the target head + TCFM.

Do not start step 6 before step 1 is at least in flight and step 5 exists; do not start step 10
before step 9 has a verdict.

---

## Appendix A — file map for the implementation

| File | Change |
|---|---|
| `scripts/eval_surgvla.py` | new: SurRoL rollout, 7-D→5-D adapter, 50-trial loop, per-task JSON |
| `scripts/benchmark.py` | register `surgvla` benchmark (train/eval), per-level and all-task tracks |
| `src/surgicalvla/modules/relations.py` | new: pairwise relation encoder, canonical ordering, permutation augmentation |
| `src/surgicalvla/modules/target_head.py` | new: 9-D target regression, grasp-event targets, scheduled sampling |
| `src/surgicalvla/modules/skill_head.py` | new: 6-way classifier, pseudo-label derivation, debounce, per-skill durations |
| `src/surgicalvla/modules/se3.py` | new: SO(3)/SE(3) integration for action chunks (or extend `orientation.py`) |
| `src/surgicalvla/modules/object_encoder.py` | K candidates, relation features, order invariance, confidence |
| `src/surgicalvla/modules/modeling_smolvla_moe.py` | heads, losses, target token feedback, adaptive horizon, stall abort |
| `src/surgicalvla/modules/configuration_smolvla_moe.py` | flags in §6.9, all default off |
| `src/surgicalvla/training/augment.py` | state dropout, camera dropout |
| `src/surgicalvla/evaluation/surgvla.py` | new: 7-D→5-D adapter, gripper mapping, task metadata (unit-tested) |
| `src/surgicalvla/evaluation/` | target-hit rate, needle pose error, handover metrics |
| `configs/ablations/arms.yaml` | arms A0–A8 with explicit switch sets |
| `configs/benchmarks/surgvla/sft.yaml` | per-level recipe (LoRA, 224×224, wrist-stream setting) |
| `tests/test_v4_modules.py` | invariance, SE(3) round-trip, hysteresis, stop-grad, shapes, adapter |

## Appendix B — external numbers used in this document (reported, not reproduced)

| Claim | Number | Source | Reproduced here? |
|---|---|---|---|
| SurgVLA-Bench OpenVLA | 36/2/76/8/2/72/0/0 = 24.5 | arXiv 2606.29247, Table 2 | no |
| SurgVLA-Bench π0 | 76/0/0/0/4/6/56/2 = 18.0 | same | no |
| SurgVLA-Bench π0.5 | 78/8/0/36/10/14/12/0 = 19.75 | same | no |
| SurgVLA-Bench SmolVLA | 0/8/0/0/0/10/0/0 = 2.25 | same | no |
| SmolVLA single-task T1-1 | 82% | paper text (author clarification) | no |
| SurgVLA-Bench protocol | 50 trials/task; 100/150 steps; per-level LoRA; 4×A6000 | paper §3.1 | no |
| SurgVLA dataset | 800+ trajectories, ~40k frames, 11.6 GB | README + HF tree | audited, not trained |
| SurgicAI BC | 0.96/1.00/0.97/0.83/0.92 | arXiv 2406.13865, Table 1 | no |
| SurgicAI TD3+HER+BC | 0.96/0.97/0.91/0.98/1.00 | same | no |
| SurgicAI hierarchical handoff | 0.60 | same, Table 3 | no |
| SurgicAI R3M handoff | 0.80 front / 0.98 back | same, Table 2 | no |
| ORBIT-Surgical needle handover | single BC 0%, staged BC 40% (10 trials) | arXiv 2404.16027 §IV-B | no |
| ORBIT-Surgical RL sim-to-real lift | 50% (20 trials) | same §IV-D | no |
| SutureBot ACT | 9/10 pickup, 8/10 throw, 4/10 pull, 9/10 knot, 1.5 mm, 3/10 end-to-end | SutureBot paper | no |
| SutureBot π0 | 1.9 mm, 0/10 end-to-end | same | no |
| GR00T-H | 25% end-to-end suturing, 64% over 29 subtasks | Open-H-Embodiment paper | no |
| SRT-H | 100% on 8 unseen ex vivo gallbladders | arXiv 2505.10251 | no |
| RoboNurse-VLA | 100% static / 95% dynamic handover | reported | no |
| SkilledVLA real pong toss | 5% → 60% | arXiv 2611.41634 | no (method template only) |
| SkilledVLA sim total | 53% → 74% | same | no |

Every row in Appendix B must be replaced by a reproduced number, or explicitly labelled
"reported", before it appears in the paper.

## Appendix C — dataset audit checklist

1. `dataset_info.json`: split names, shard counts, `numBytes`; expected 4×75 (L1/L2-1/L2-2) and
   8×25 (L3).
2. `features.json`: action 7 float32, state 7 float32, images 224×224×3 uint8 PNG, language text +
   512-D embedding.
3. Decode one episode per level; print the first and last instruction; confirm the instruction is
   constant within an episode and matches the task name. Expected strings (verified by `strings` on
   one shard per split): `level_1` = "pick up the gauze" / "pick up the needle" / "touch the red
   blood spot on the kidney"; `level_2_1` = the same three (simple); `level_2_2` = "pick up the
   gauze , not the needle" / "pick up the needle , not the gauze" / "clip the red blood point on
   the vein"; `level_3` = "pick up the gauze and place it on the block" / "pick up the gauze and
   place it on the red target point on the spleen". The punctuation/spacing is part of the string;
   do not normalise it if you want an exact reproduction.
4. Action/state ranges: print min/max per dimension; confirm translations are in the expected
   units and yaw is in the expected range; confirm the gripper channel is in [−0.5, +0.5] or
   thresholdable.
5. Replay: feed recorded actions through the 7-D→5-D adapter and the SurRoL step; compare the
   resulting end-effector trajectory to the recorded state. Record the max deviation.
6. Checksums: hash every file; store the manifest in `analysis/`; re-check before training.
7. Licence: record the exact permission status and the date; if none, do not train the finalist
   until the fallback or permission is in place.

## Appendix D — protocol checklist for every surgical table

- [ ] Track (`per_level` / `all_tasks`) stated.
- [ ] Level and task IDs stated.
- [ ] Training steps, LoRA rank, seeds stated.
- [ ] Trial count (50 or 100), trial seeds, step limit stated.
- [ ] Simulator commit and SurRoL asset version stated.
- [ ] Wrist-stream setting (`main` / `real`) stated.
- [ ] Action adapter version and gripper/yaw rules stated.
- [ ] Success predicate unchanged from the release.
- [ ] Per-task success + Wilson interval + per-level mean + overall mean.
- [ ] Paired comparison to the control with McNemar and disagreement rate.
- [ ] Latency mean/p95 and whether chunks were executed.
- [ ] "Reported" vs "reproduced" label on every external number.
