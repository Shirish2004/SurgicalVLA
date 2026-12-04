# Config reference

Every benchmark has two configs, `configs/benchmarks/<benchmark>/sft.yaml` and `rl.yaml`.
Any key can be overridden on the command line after `--` as `section.key=value`, for example:

```bash
python scripts/benchmark.py train sft --benchmark libero -- run.steps=20000 smolvla_moe.moe_variant=matched hub.push=false
```

Defaults below are the LIBERO values; RoboTwin and VLABench differ only where noted. "Change?"
says whether a user normally touches the key.

## SFT config (`sft.yaml`)

### Top level

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `benchmark` | `libero` | benchmark name; used in the Hub model name | no |

### `project:` logging and run identity

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `wandb_project` | `surgical-vla` | W&B project | no |
| `wandb_mode` | `online` | `online`, `offline` (sync later with `wandb sync`) or `disabled` | `disabled` for smoke tests |
| `entity` | `building-text` | W&B team or user; `null` = your default account | if your W&B entity differs |
| `run_name`, `notes`, `tags` | — | W&B labels | optional |
| `wandb_id` | unset | resume a W&B run whose checkpoint lacks the run id | only for old checkpoints |
| `log_every` | 20 | scalar logging interval (steps) | rarely |
| `val_every` | 200 | offline validation interval (action error on held-out demos) | rarely |
| `save_every` | 2000 | checkpoint interval | larger for long runs to save disk |

### `run:` optimisation

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `steps` | 50000 | total optimiser steps (the budget; fix it before the run) | yes, per experiment |
| `seed` | 0 | torch / numpy / random seed and the data order | 0, 1, 2 for the 3-seed protocol |
| `batch_size` | 24 | frames per micro-batch | lower if out of memory |
| `grad_accum` | 4 | micro-batches per step (effective batch = batch_size × grad_accum) | raise when lowering `batch_size` |
| `device` | `cuda` | device | no |
| `ckpt_dir` | `outputs/<b>/sft` | output directory (also set by `--out`) | per run |
| `streaming` | false | false = read the local dataset copy (has a validation split); true = stream from the Hub | false |
| `streaming_buffer_size`, `streaming_seed` | 1000, 42 | shuffle buffer when streaming | no |
| `amp` | true | bf16 autocast | no |
| `ema_decay` | 0.999 | EMA of weights, validated as `val_ema/*` | no |
| `val_samples` | 640 | validation frames per check | no |
| `resume` | unset | `true` or a path; prefer `--resume` | via the launcher |
| `pretrained` | unset | start from a checkpoint other than `smolvla_base` | ablations only |

### `dataset:`

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `root` | null (RoboTwin: local path) | local dataset directory | only for local copies |
| `camera_map` | per benchmark | dataset camera key → policy camera (`camera1..3`) | no; must match `rl.yaml` and evaluation |
| `episodes` | all | list or JSON file of training episodes (`configs/data/libero_<suite>_episodes.json`) | one-suite and data-efficiency runs |
| `episode_blocks` | RoboTwin: `{block: 550, take: 50}` | first `take` episodes of every `block` (the clean-50 protocol) | no |
| `val_fraction` | 0.01 | share of episodes held out for offline validation | 0.01–0.1 |
| `split_seed` | 0 | seed of the train/val split | no |

### `model:` the SmolVLA backbone

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `policy_type` | `smolvla_moe` | SurgicalVLA; `surgical` is the legacy skill-routed model (`docs/legacy_skill_routed_moe.md`) | no |
| `vlm_model_name` | SmolVLM2-500M-Video-Instruct | VLM backbone | no (VLM changes are a separate, planned study) |
| `chunk_size` | 50 | actions predicted per chunk | no |
| `n_action_steps` | 50 | actions executed per chunk at inference (protocol horizon) | no |
| `n_obs_steps` | 1 | observation history | no |
| `freeze_vision_encoder`, `train_expert_only` | true, true | which parts train | VLM-change study only |
| `num_vlm_layers` | 16 | truncated VLM depth | no |
| `expert_width_multiplier` | 0.75 | action-expert width relative to the VLM | no |
| `gripper_dims` | `[6]` (RoboTwin `[6, 13]`) | action dims that command grippers (phases, pseudo-labels) | no |
| `scheduler_decay_steps` | 50000 | cosine decay length; keep equal to `run.steps` | with `run.steps` |
| `attention_mode`, `load_vlm_weights`, `add_image_special_tokens`, `adapt_to_pi_aloha` | — | SmolVLA settings | no |

### `smolvla_moe:` SurgicalVLA components

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `moe_variant` | `upcycled` | action-expert FFN: `upcycled` (3× dense compute), `matched` (1× compute), `dense`, `dense_param_matched` | ablations |
| `object_input` | `objects` | object tokens from past-only perception: `none`, `objects` (3 phrase candidates + end effector), `grid` (control: same encoders, 2×2 grid). Sets `num_objects`, `obj_pose_dim` (8), `obj_sam_feat_dim` and the per-object token layout | ablations |
| `obj_candidates` | 3 | target-phrase instances per frame (must match the cache) | no |
| `aux_source` | `expert` | what the auxiliary heads read: `expert` (trainable with a frozen VLM) or `prefix` | no |
| `vlm_lora_rank` | 0 | LoRA on the frozen VLM (0 = off; 16 in the LoRA arms) | `*_lora` arms |
| `vlm_lora_alpha` | 16 | LoRA scale alpha / rank | no |
| `vlm_lora_parts` | `[text]` | `text` (16 decoder layers) and/or `vision` (SigLIP) | `vision_lora_vis` arm |
| `object_token_ablation` | `none` | evaluation probe: `zero` or `shuffle` the object tokens (`-- --policy.object_token_ablation=zero`) | evaluation only |
| `num_experts`, `num_shared_experts`, `moe_top_k` | 4, 1, 2 | MoE shape | no |
| `moe_aux_loss_weight` | 0.01 | Switch load-balancing loss | no |
| `aux_vision` | true | auxiliary vision heads trained on pseudo-labels (needs the cache) | arms |
| `latent_cot` | true | latent reasoning tokens predicting a future visual embedding | arms |
| `use_cot` | true | explicit CoT text in the prefix; trains only with `aux.cot_traces: true` | arms |
| `cot_max_tokens`, `cot_refresh_interval` | 48, 10 | CoT length and refresh interval (chunks) at inference | no |
| `cot_curriculum_steps` | 25000 | >0: probability of explicit text decays to 0 over these steps (latent stays); after it ends, inference decodes no explicit text | keep at half of `run.steps` |
| `phase_loss_weight` | 0.1 | phase classification from pseudo phase segments | no |
| `pose_aux_loss_weight`, `num_object_tokens`, `num_objects`, `obj_tracker_mode` | — | object-centric 6-D tokens; off without labels | no |
| `expert_cross_attn_vlm_layers` | 0 | must equal `num_vlm_layers` (0 = all) | no |
| `use_reinflow` | false | ReinFlow noise head; switched on by the RL stage | no |

Further `SmolVLAMoEConfig` fields can be set here too: `aux_feat_weight`, `aux_motion_weight`,
`aux_track_weight` (0.1 each), `aux_rel_weight` (0.02), `latent_cot_tokens` (4),
`latent_cot_horizon` (10), `latent_cot_weight` (0.1), `latent_ema_decay` (0.99),
`reinflow_min_std` / `reinflow_max_std` (0.01 / 0.15).

v2 switches (`docs/anticipatory_arch_plan.md`; all off in the SFT defaults, one arm each):

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `orient_conditioning` | `none` | `tokens`: orientation context as an action-expert context token and planner memory; `film`: FiLM on every expert layer's input norm (zero-init); `both` | arms |
| `orient_object_axis` | false | adds the label-free object axis descriptors (mask + depth PCA) from the orientation cache to the orientation context; needs `object_input: objects` | `orient_axis` arm |
| `anticipation` | false | planner queries predicting eef Δpose, rotation, gripper events and the future latent at `anticipation_horizons` | arms |
| `anticipation_horizons` | [5, 10, 25, 50] | horizons in frames | no |
| `anticipation_feedback`, `subgoal_feedback` | true | feed the predictions back to the expert as context tokens | ablation of the feedback |
| `anticipation_stopgrad` | false | detach fed-back predictions (no flow-loss gradient into the planner) | shortcut test |
| `subgoal` | false | hindsight sub-goal head (next keyframe) | arms |
| `indicators` | false | progress, time-to-sub-goal, completion and phase heads; stall is computed at inference | arms |
| `planner_width`, `planner_layers`, `planner_heads` | 512, 2, 8 | planner decoder size (8.4 M parameters) | no |
| `planner_ablation` | `none` | evaluation probe: `zero` or `shuffle` the fed-back tokens | evaluation only |
| `anticipation_weight`, `subgoal_weight`, `indicator_weight`, `orient_rot_weight` | 0.1 | loss weights | no |
| `proprio_pos_slice`, `proprio_rot_slice`, `proprio_rot_format` | LIBERO: [0, 3], [3, 6], `axis_angle`; others: unset / `none` | where the eef pose is in the state; `none` switches every orientation term off (joint-space robots) | per benchmark |
| `rotation_action_dims`, `fm_rot_weight` | LIBERO: [3, 4, 5]; 1.0 | per-dimension flow-loss logging (`fm_rot`, `fm_trans`, `fm_dim/<i>`) and an optional weight on the rotation dims | `fm_rot_weight` only in a dedicated arm |
| `moe_symmetry_break`, `moe_symmetry_noise` | `none`, 0.02 | `noise` / `reinit` makes up-cycled routed experts differ, with a small random router init | `moe_symmetry_broken` arm |
| `moe_diversity_weight` | 0 | per-token routing entropy + batch usage-entropy floor (0.9) | arms |
| `aux_warmup_steps`, `aux_ramp_steps` | 0, 0 | flow matching alone for the warm-up, then every auxiliary loss ramps in linearly | staged-curriculum runs |

The `moe:` section applies only to the legacy `surgical` policy and is ignored by `smolvla_moe`.

### `aux:` feature cache

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `sidecar_root` | `pseudolabels` | cache root (`scripts/make_pseudolabels.py`); needed by every switch that uses cached data, and drawn on logged frames | no |
| `cache_name` | null | null = the newest cache of the dataset; or a name (e.g. `oracle`) | oracle arm |
| `upload_repo` | null | Hub dataset holding shards evicted from local disk | when disk is short |
| `expect` | `{labeler: {stride: 4, input_stride: 1, causal_inputs: true}}` | manifest fields the run requires; a mismatch stops the run and names the field. The candidate count and causal mode are added automatically from the model config | when the cache settings change |
| `track_horizon` | 5 | labelled frames ahead for the point-track target and the overlay trail | no |
| `cot_traces` | true | feed explicit reasoning traces from the cache | arms |
| `orient_cache_name` | null | orientation cache (`scripts/make_orientation_cache.py`); null = the newest `orient-v*` of the dataset | `orient_axis` arm |
| `orient_expect` | `{labeler: {orientation: {version: 1}}}` | manifest fields the orientation cache must have; its base-cache hash must equal the feature cache's | when the descriptor changes |

Demo-derived targets (planner, orientation losses) need no cache: they are computed from the
dataset's `observation.state` and `action` columns and kept as a small `.npz` under
`<sidecar_root>/.demo/<dataset>/`.

### `logging:` images

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `enable_visual_logging` | true | camera frames, action plots, MoE heatmap, pseudo-label overlays | no |
| `log_every_n_steps` | 400 | image interval | no |
| `grad_diag_every` | 400 | per-loss gradient norms and pairwise cosines (one extra forward; 0 = off) | 0 for speed |
| `grad_warn_evals` | 3 | flag `grad/warn/<loss>` and warn when a loss's gradient has a negative cosine with `fm_loss` for more consecutive diagnostics than this | no |
| `log_dir` | `logs` | TensorBoard sub-directory | no |

### `hub:` model upload

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `push` | true | push the final checkpoint to `<namespace>/surgical-vla-<model-name>` | false for smoke tests |
| `namespace` | `Shirish24` | Hub user or organisation | no |
| `model_name` | null | null = derived from the run (`libero-sft-upcycled-s0`); or a template with `{benchmark}`, `{stage}`, `{variant}`, `{mode}`, `{seed}` | to tell apart runs with identical settings |
| `private` | true | create the repository private | false at release |
| `push_every_save` | false | also push intermediate checkpoints | rarely |
| `collection` | `surgical-vla` | Hub collection that gathers all models | no |

## RL config (`rl.yaml`)

### Top level

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `benchmark` | `libero` | selects the benchmark contract the run is checked against | no |
| `checkpoint` | `outputs/<b>/sft` | SFT model to start from (newest policy under a directory, or a Hub id) | point it at your SFT run |
| `checkpoint_revision` | null | Hub revision | when using a Hub id |
| `stats.path` | null | null = the checkpoint's own normaliser (required for a fair start) | no |
| `project.*` | — | as in SFT | — |

### `env:` simulator

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `backend` | `lerobot` | environments built exactly as `lerobot-eval` builds them | no |
| `endpoint` | null (RoboTwin/VLABench: `tcp/127.0.0.1:7448`) | Docker simulator server | no |
| `env_kwargs` | LIBERO: 360×360, `init_states: false` | `init_states: false` = fresh seeded layouts, never the 50 evaluation layouts | **never set true** |
| `suite` | `libero_10` (RoboTwin: 50 tasks; VLABench: 21 primitive) | tasks RL trains on | per experiment |
| `tasks`, `val_tasks` | null | task subsets | optional |
| `val_suites` | all 4 LIBERO suites (others: null = the training suite) | validation suites, which show forgetting | keep all |
| `camera_map` | per benchmark | policy camera → simulator camera | no |
| `action_slice`, `action_scale`, `action_clip`, `gripper_sign`, `env_gripper_dims` | per benchmark | action conversion; checked against the contract | no |
| `n_exec_steps` | 50 | actions executed per chunk in rollouts (the protocol horizon) | no |
| `max_steps`, `max_decisions` | 520, 11 (RoboTwin 1200, 24) | episode length cap | no |
| `frame_every` | 5 | frame stride of the logged validation rollouts | no |

### `training:` SFT + RL

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `mode` | `sequential` | `sequential` = RL only; `joint` = RL + λ·FM every update; `interleaved` = FM updates between RL updates | per experiment |
| `lambda` | `{start: 1.0, end: 0.1, kind: cosine, steps: 200}` | λ schedule for `joint` (`constant, linear, cosine, exp`) | R3 experiment |
| `interleave_every`, `sft_steps` | 1, 1 | `interleaved` cadence | interleaved only |

### `demo:` demonstrations for joint and interleaved modes

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `repo_id`, `revision` | the SFT dataset | streamed demonstrations | no |
| `batch_size`, `buffer_size` | 8, 1000 | demo batch and shuffle buffer | no |
| `episode_blocks` | RoboTwin clean-50 | same episode filter as SFT | no |
| `rename_map` | as SFT `camera_map` | dataset → policy cameras | no |

### `rl:` ReinFlow-GRPO

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `group_size` | 8 | rollouts per start state (GRPO group) | R5 experiment |
| `sde_steps` | 5 | denoising steps during rollouts | rarely |
| `clip` | 0.2 | ratio clip | rarely |
| `kl_coef` | 0.01 | k3 KL to the frozen SFT reference | R4 experiment |
| `entropy_coef` | 0.001 | entropy bonus on the noise scale | rarely |
| `adv_eps` | 1e-8 | numerical floor of the advantage std | no |
| `success_reward` | 1.0 | sparse success reward | no |
| `position_weight`, `orientation_weight`, `target_pose_6d` | 0.3, 0.3, null | dense pose terms, active only if the simulator reports object pose | no |
| `val_seed`, `val_tasks_per_suite`, `val_episodes_per_task`, `val_frames_per_task` | 1234, 10, 2, 4 | validation size and logged frames | lower for speed |

### `run:`

| Key | Default | What it is for | Change? |
|---|---|---|---|
| `iters` | 200 | RL iterations (the fixed budget) | per experiment |
| `lr` | 1e-6 | learning rate | carefully |
| `micro_batch` | 4 | chunks per backward pass | lower if out of memory |
| `val_every`, `save_every` | 10, 25 | validation and checkpoint intervals | no |
| `out_dir` | `outputs/<b>/rl` | output (`final/` = the trained model). Use a separate directory per mode | per run |
| `seed` | 0 | seed | 0, 1, 2 |
| `resume` | false | continue from `rl_state.pt` (or `--resume`) | via the launcher |

### `hub:`

As in SFT. RL models are named `<b>-rl-<mode>-<suite>-s<seed>`.

## v3 switches (docs/vla_gap_report.md)

All default to off, so every earlier run and checkpoint behaves as before.

| Key | Default | What it is for |
|---|---|---|
| `run.fp32_trainable` | false | keep trainable parameters in FP32 under BF16 autocast (AdamW updates that BF16 weights would round away) |
| `run.image_aug.enabled` | false | GPU image augmentation in training: `crop_scale` 0.9, `rotate_deg` 5, `brightness`/`contrast`/`saturation` 0.2, `hue` 0.05, `prob` 1.0 |
| `smolvla_moe.lang_contrast_weight`, `lang_contrast_margin` | 0, 0.05 | hinge: flow error under another row's instruction must exceed the error under the true instruction by the margin |
| `smolvla_moe.lang_film`, `lang_film_width` | false, 256 | FiLM on every expert layer from the pooled VLM output over the instruction tokens (zero-init) |
| `smolvla_moe.termination` | false | progress / done / has-next head trained from demonstration timing (`termination_window` 10 frames, `termination_weight` 0.1) |
| `smolvla_moe.termination_gate_subgoal` | true | scale the planner's fed-back sub-goal token by p(has-next) |
| `smolvla_moe.halt_on_done`, `halt_threshold`, `halt_patience` | false, 0.9, 2 | hold pose after `halt_patience` chunks with p(done) above the threshold |
| `smolvla_moe.orient_boundary` | false | box and tool-axis cone hinge on the denoised chunk (cone fitted from demonstrations: `orient_boundary_quantile` 0.995 + `orient_boundary_margin_deg` 5) |
| `smolvla_moe.orient_boundary_project` | false | project each executed chunk into the box and cone at inference |
| `smolvla_moe.rot_action_scale` | 0.5 | controller rotation per unit action (LIBERO OSC: 0.5 rad) |

Evaluation switches (environment, `scripts/lerobot_eval.py`): `SVLA_EVAL_TRAJ` (1: write `trajectories/episodes.jsonl` and per-rollout arrays), `SVLA_SAVE_TRAJ` (1: keep the arrays), `SVLA_LANG_MODE` (`normal`, `blank`, `swap`), `SVLA_OBV_CONE` (cone file from `tools/fit_orientation_cone.py`), `SVLA_EVAL_FPS` (20). Aggregate with `scripts/publication_report.py --runs name=dir ... --out dir`.
