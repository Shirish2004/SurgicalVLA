# SurgicalVLA-K: training methodology

This is how the model in `src/surgicalvla/kvla/` is trained, evaluated and logged. The architecture
is in `docs/sota_plan.md` §3.0 (Fig. 1 and Fig. 2 in `docs/fig/`); this file covers the procedure.

## 1. What is trained

| Part | Default | Trainable | Learning rate | Precision |
|---|---|---|---|---|
| Vision tower (SigLIP) | SmolVLM2-500M | LoRA r32 on q/k/v/out/fc1/fc2 | 1e-4 | LoRA fp32, base bf16 |
| Connector (pixel shuffle + projection) | SmolVLM2 | full | 1e-4 | fp32 master |
| Language layers (16 of 32) | SmolLM2 | LoRA r32 on q/k/v/o/gate/up/down | 1e-4 | LoRA fp32, base bf16 |
| State token, classical tokens | new | full | 1e-4 | fp32 |
| Action expert (6 blocks, d=512), heads, FAST head | new | full | 1e-4 | fp32 |

`model.vlm_mode` selects `frozen`, `lora` (default) or `full`. In `full` mode every VLM weight
trains at `optim.lr_vlm` = 1e-5 with fp32 master weights and gradient checkpointing
(`configs/kvla/full_vlm.overrides`). Weights that train are always held in fp32: the earlier precision
audit showed that bf16 weights at these learning rates mostly do not move.

**How the VLM learns.** Knowledge insulation: the flow loss does not reach the VLM, because the
expert reads a detached prefix. The VLM is trained by the discrete action-token loss (DCT of the
chunk, 8 coefficients × 10 dimensions, 255 levels) through 80 parallel queries over the prefix. This
keeps the VLM's representations shaped by a cross-entropy objective, as in π0.5/π0.6, while the expert
regresses continuous actions. The target and mode heads read the detached prefix by default
(`heads_train_backbone: false`).

Trainable size with the defaults is 61.4M of 352.5M, including 14.0M LoRA parameters.

## 2. Data

| Dataset | Use | Episodes / frames | Schema |
|---|---|---|---|
| SurgVLA-Bench `level_21` (Hub `Kanden1112/surg-vla-dataset`, `lerobot/`) | first surgical training run | 300 / 9,538 | 7-D state (position, Euler xyz, jaw); action = next state − state |
| SurgVLA `level_1`, `level_22`, `level_3` | per-level runs | 300 / 9,582; 300 / 9,538; 200 / 14,504 | same |

The SurgVLA data have no declared licence (caveat S1 in the plan): they are used for research
training and evaluation only, and no weights trained on them are released until permission is granted.

### 2.1 Labels the model derives for itself

`scripts/kvla_labels.py` runs once per dataset on the state and action columns only (no images) and
writes `data_kvla/<name>.pt`:

- **Action space.** In SurgVLA the action is exactly the state difference, so model actions are
  computed from the future-state chunk (`actions: states`), in the world frame. For datasets with
  native delta actions, `calibrate` fits the action unit by least squares over all frames.
- **Model action per step:** position delta in action units, rotation delta as 6-D, gripper closure in
  [0, 1]. Ten numbers per step.
- **Target pose T:** the end-effector pose at the next gripper event or at the chunk end, whichever
  comes first.
- **Mode:** reach / grasp / transport / align / release / hold, from gripper state, gripper events and
  speed. The speed threshold is 10% of the dataset's median step length.
- **Returns:** sparse time-to-completion reward (−1 per step, 0 at success, −C at failure), normalised
  per task to (−1, 0). Used by the value model.
- **Action statistics** for normalisation.

None of these needs a human label or a simulator pose beyond the robot's own state.

## 3. Training stages

`scripts/train_kvla.py --stage {policy, value, indicators, all}`.

1. **Precision SFT (policy, I = +).** When no indicator file exists, every frame is treated as
   positive. This is stage 2 of the RECAP pipeline and is the first run on each dataset.
2. **Value model.** A smaller backbone (8 VLM layers, LoRA r16) with a 201-bin head is trained by
   cross-entropy on two-hot returns.
3. **Indicators.** The value model scores every frame. Advantages are n-step (one chunk:
   N = 10 for SurgVLA). Per-task thresholds keep the top 40% as positive.
   Interventions are forced positive. Output: `data_kvla/<name>_indicators.pt`.
4. **Advantage-conditioned policy.** Retrained from the anchor (`init_from`) on all data with the
   indicator as input, dropped 30% of the time.
5. **Experience iterations.** Rollouts are recorded (`scripts/eval_kvla.py --record`), appended with
   success flags, and steps 2–4 are repeated from the anchors.

With demonstrations only, every episode succeeds, so the indicator separates faster from slower
segments. Failures and interventions only enter once rollouts are recorded.

### 3.1 Optimiser and schedule

- AdamW (β = 0.9, 0.95), weight decay 1e-4 (0 on LoRA), gradient clip 1.0.
- Linear warm-up, then cosine decay to 10%.
- Micro-batch 8 × 4 accumulation = 32 samples per step.
- bf16 autocast.
- **Steps:** SurgVLA 12k (about 40 epochs of 9.5k frames). Watch validation from step 5k for
  overfitting; the best checkpoint by validation end error is kept in `checkpoints/best`.
- **Target head:** the uncertainty σ̂ has a floor (`sigma_min` 0.005) and its NLL is β-weighted
  (`nll_beta` 0.5). Without the floor σ̂ fell below the real error and the gradient norm reached
  150–260, which clipping turned into much smaller updates for every module.
- **VLM signal:** the action-token loss is weighted 1.0 (`w_fast`); under knowledge insulation it is
  the only loss that reaches the VLM.
- **Execution horizon:** 10 executed steps per plan on every dataset.
- **Probes** (CLAUDE.md §2.2) use `configs/kvla/probe.overrides`: 1,000 steps.

### 3.2 GPU governor

Every optimiser step calls the governor, and the duty cycle (0.85) is applied on 34 layer hooks.
Utilisation, memory, sleep and breaches are logged with the metrics.

## 4. Logging and visualisation

| Where | What |
|---|---|
| console / `outputs/kvla/queue.log` | timestamped lines: `·` training, `↑` validation improved, `✓` saved, `⚠` failure |
| `<run>/policy/metrics.csv` | every logged step: all losses, gradient norm, learning rate, governor stats, validation metrics |
| `<run>/policy/viz/step_N.png` | four held-out chunks: camera frame; x–y path of the demo, the policy and the kinematic prior; predicted target T̂ against the self-derived T; gripper closure over the chunk |
| W&B `building-text/surgicalvla-k` | the same scalars and the figure as `val/chunks` |
| phone | queue start, done and failure through `notify` |

**Validation.** Held out by episode, 5% with a fixed seed, stored in `<run>/policy/split.json`. Every
`val_every` steps the trainer logs:

- the validation losses;
- mean and end-point position error of the sampled chunk (10 Euler steps, I = +);
- rotation error in degrees;
- gripper agreement;
- target-head position and rotation error, and mode accuracy;
- the same chunk errors for the kinematic prior alone.

The gap between the policy and its own prior shows what the flow expert adds beyond the analytic path.

## 5. Evaluation

- **During training:** `scripts/kvla_rollout_watch.py` watches a run's `checkpoints/` and rolls out
  every 500-step checkpoint in SurRoL on one task the model was trained on (T2-1 for level 2-1, T1-1
  for level 1, T3-1 for level 3), 2 seeds. It writes `<run>/policy/rollouts/step_N/*.mp4`,
  `summary.json` per step and `success.csv`. Videos stay offline. The queue starts one watcher per run.
- **Simulator:** `scripts/surrol_server.py` (pixi `libero` environment) runs the environment classes
  of the released eval scripts headless with EGL; the policy side talks to it over a loopback socket.
- **Action path:** the policy's 10-step state chunk is converted back to states (`states_from_chunk`);
  each step sends the difference between the next target state and the current measured state
  through the released 7-D → 5-D adapter (`src/surgicalvla/evaluation/surgvla.py`). The gripper is
  sent as open/closed from the predicted jaw closure.
- Full protocol (50 trials per task, statistics, published scores): `docs/evaluation.md`.

A result is claimed only with a confirmed full evaluation, at least 3 seeds and W&B logs (CLAUDE.md §1).

## 6. Commands

```bash
# labels (once per dataset)
pixi run -e dev python scripts/kvla_labels.py --schema surgvla \
  --root /media/protomate/Seagate/shirish/surgical_bench/hf_surgvla/lerobot/level_21 --horizon 10 \
  --out data_kvla/surgvla_level_21.pt

# training queue (L2-1 LoRA, L2-1 full VLM, L1, L3), each with a rollout watcher, detached
setsid nohup scripts/run_kvla_queue.sh &

# one stage, with overrides
pixi run -e dev python scripts/train_kvla.py --config configs/kvla/surgvla_level_21.yaml --stage policy \
  run.seed=1 run.out=outputs/kvla/surgvla_level_21/seed1

# full RECAP cycle
pixi run -e dev python scripts/train_kvla.py --config configs/kvla/surgvla_level_21.yaml --stage all
```
