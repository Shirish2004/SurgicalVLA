# Evaluation protocol (Stage-1, fixed 2026-11-30 before the queued test runs)

## Checkpoint selection
- Every model is evaluated at the **final checkpoint of its fixed training budget**: `step_8000`
  for the 8k arms, `step_25000` for the 25k models, the released revision for `lerobot/smolvla_libero`.
- No held-out split exists (`dataset.val_fraction=0.0`: all 432 Spatial demonstrations train every
  model), so no validation-based selection is used. Intermediate checkpoints are never evaluated
  for selection, and test success never chooses a checkpoint, a horizon or a hyperparameter.
- The action horizon is each checkpoint's saved `n_action_steps` (50) for every method. The
  horizon sweep (`results/horizon_sweep/`, fresh layouts, not the test init states) is exploratory
  and does not change the protocol number.

## Simulator and episodes
- LeRobot's canonical LIBERO Docker image (`benchmark.py eval`, sim server on one port), 360x360
  observations, the deterministic ODE sampler.
- LIBERO-Spatial: 10 tasks x the 50 benchmark init states, eval seeds 1000, 2000, 3000. Episode
  `i` of task `t` uses init state `i` for every model and seed, so all comparisons are paired.
- Per-episode records (task, init state, success, length, outcome) in `<root>/episodes.jsonl` and
  `<root>/<suite>/seed*/eval_info.json`; runs resume per (model, seed).

## Matched comparisons (the only ones used for claims)
| pair | baseline | ours | shared |
|---|---|---|---|
| 8k | `smolvla` arm (SmolVLA architecture, dense expert, no additions) | `full` arm | data, steps, batch 16x2, LR schedule, seed 0, harness |
| 25k | `smolvla_25k` (same overrides, 25k steps) | `full_25k` | as above |
| ablations | `full` arm | one component changed per arm | as above |

`lerobot/smolvla_libero` (released, trained by its authors on all four suites with their own
recipe) is a reference row only, never a matched baseline.

## Statistics
- Success rate per task and suite; 95% CI by cluster bootstrap over (task, init state) and Wilson.
- Paired tests on identical (task, init state, eval seed): McNemar exact test and paired bootstrap
  of the difference; effect size = difference in percentage points with its CI. A difference is
  called significant only when the paired test gives p < 0.05.
- One training seed per model (seed 0) in Stage 1: training-seed variance is not measured, and the
  CIs cover evaluation noise only. Reported as such.

## Probes (inference-time, reliance only)
`object_token_ablation=zero|shuffle` on `full_25k` measure how much the trained model relies on the
object tokens; they do not measure the gain from training with them (the arms do).

## Latency / VRAM
Measured alone on the GPU (no concurrent training), batch 1, after the evaluation queue.

## Commands
`nohup bash scripts/run_stage1_evals.sh > results/plan/stage1_evals.log 2>&1 &`
(train lane log: `results/plan/stage1_train_lane.log`).
