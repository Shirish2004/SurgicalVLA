# Evaluation guide (surgical scope)

How SurgicalVLA-K is evaluated, what is compared with what, and which numbers may be quoted. The
model is in [`architecture.md`](architecture.md), training in [`kvla_training.md`](kvla_training.md),
and the full plan with the gates in [`sota_plan.md`](sota_plan.md). LIBERO, LIBERO-Plus and VLABench
were dropped on 2026-12-14 and are not evaluated.

## 1. SurgVLA-Bench (primary)

SurRoL/PyBullet, a PSM arm seen by the ECM camera, 8 tasks in 3 levels (arXiv 2606.29247, MICCAI
2026; code `github.com/VCL-HNU/SurgVLA`).

| Level | Tasks | Steps per episode | Training data |
|---|---|---|---|
| L1 | T1-1 gauze pick, T1-2 needle pick, T1-3 electrocoagulation | 100 | `level_1`, 300 episodes |
| L2 | T2-1 gauze pick with distractors, T2-2 needle pick with distractors, T2-3 vessel clipping | 100 | `level_21`, 300 episodes |
| L3 | T3-1 pick and place, T3-2 hemostasis | 150 | `level_3`, 200 episodes |

`level_22` holds contrastive instructions for the language probe; it is not a training level.

### 1.1 How a rollout runs

- `scripts/surrol_server.py` runs in the pixi `libero` environment (Python 3.10, gym 0.25,
  PyBullet). It loads the environment classes of the released eval scripts
  (`surrol/tasks/task*_test_smolvla_eval.py`) without importing their model code, renders headless
  with the EGL plugin, and serves reset/step/oracle over a loopback socket.
- The policy side (`src/surgicalvla/kvla/surrol.py`) feeds the 224×224 ECM image as both camera
  inputs, as the released script and the dataset do (main and wrist images are identical in the data).
- Each plan predicts a 10-step state chunk; all 10 steps execute before the next plan. Each step
  sends the difference between the next target state and the measured state through the released
  7-D → 5-D adapter (`src/surgicalvla/evaluation/surgvla.py`): position delta / 0.01 / scaling,
  rescaled when its largest component exceeds 1; yaw delta clipped to ±0.4; gripper `g − 0.3`
  binarised to ±0.5.
- Success is the task's own `is_success` from the released environment classes.

### 1.2 During training

`scripts/kvla_rollout_watch.py` rolls out every 500-step checkpoint on one trained task (T2-1, T1-1
or T3-1) with 2 seeds and stores, under `<run>/policy/rollouts/`:

- `step_N/<task>_seed<k>_<success|fail>.mp4` (annotated with step, gripper command and success);
- `step_N/summary.json` and `success.csv`.

These are progress checks only. They never select a model and are never quoted as results.

### 1.3 Full evaluation

- 50 trials per task, the published protocol; 100 trials for any cell below 5%.
- Common initial states (trial seeds recorded in the run manifest) across every arm.
- Tracks: `per_level` (one model per level, comparable to the published table) and `all_tasks`
  (ours only). Every table names its track.
- 3 training seeds for a default change, 2 for an arm.
- Statistics: Wilson 95% interval per cell, paired McNemar and paired bootstrap for differences. A tie
  within 2 SE is a tie.
- Report always: track, steps, seeds, simulator commit, adapter version, wrist setting, flow steps,
  executed steps, latency mean/p95, safety-filter interventions, and "reported" vs "reproduced".

### 1.4 Published numbers (reported, not reproduced here)

| Model | T1-1 | T1-2 | T1-3 | T2-1 | T2-2 | T2-3 | T3-1 | T3-2 | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenVLA | 36 | 2 | 76 | 8 | 2 | 72 | 0 | 0 | **24.5** |
| π0 | 76 | 0 | 0 | 0 | 4 | 6 | 56 | 2 | 18.0 |
| π0.5 | 78 | 8 | 0 | 36 | 10 | 14 | 12 | 0 | 19.75 |
| SmolVLA | 0 | 8 | 0 | 0 | 0 | 10 | 0 | 0 | 2.25 |

To beat: 24.5 average; 38.0 (L1), 27.3 (L2), 29.0 (L3) per level. Before any comparison, the
oracle must pass (≥90% on every task) and the SmolVLA row must be reproduced (`sota_plan.md` §9, Gate M0).

## 2. Handover benchmarks (planned)

HandoverSim (human → robot) and R2HandoverSim (robot → human) with their published splits and an
explicit observation track (`rgb`, `rgbd`, `pcd`). Harnesses are not installed yet; see `sota_plan.md` §5.2–5.3.

## 3. ScrubBench (own, planned)

Isaac Sim 6.2 scrub-nurse benchmark, Piper first, whole-body control: [`sat_bench_plan.md`](sat_bench_plan.md).
External benchmarks come first; baselines get equal budgets.

## Datasets

A dataset enters training only after its licence and schema are recorded here.

| Dataset | Licence | Schema | Status |
|---|---|---|---|
| SurgVLA-Bench (`Kanden1112/surg-vla-dataset`, LeRobot export) | none declared: research use only, no released weights until permission ([`surgvla_permission_request.md`](surgvla_permission_request.md)) | 224×224 main + wrist (identical), 7-D state (position, Euler xyz, jaw), 7-D action = next state − state, fps 1 | in use (levels 1, 2-1, 3) |
| SurRoL task code (regeneration fallback) | MIT | same as above | not started |
| WardZero `lerobot_scrub` | Apache-2.0 | head RGB, 29-D state, 32-D action | ScrubBench pipeline tests |
