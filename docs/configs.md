# Config reference (SurgicalVLA-K)

One YAML per dataset in `configs/kvla/`: `surgvla_level_1.yaml`, `surgvla_level_21.yaml`,
`surgvla_level_3.yaml`. Any key can be overridden after the arguments of `scripts/train_kvla.py` as
`section.key=value` (the value is parsed as YAML):

```bash
pixi run -e dev python scripts/train_kvla.py --config configs/kvla/surgvla_level_21.yaml --stage policy \
  run.seed=1 run.out=outputs/kvla/surgvla_level_21/seed1 optim.steps=6000
```

Override bundles: `full_vlm.overrides` (full VLM fine-tuning: `vlm_mode=full`, gradient
checkpointing, `lr_vlm` 1e-5, batch 4 × 8) and `probe.overrides` (1,000-step probe).
`libero_spatial.yaml` belongs to the archived LIBERO phase and is not run.

## `run:`

| Key | Default | Meaning |
|---|---|---|
| `name` | `kvla-surgvla-l21` | W&B run name (the stage is appended) |
| `out` | `outputs/kvla/<level>/seed0` | run directory; the stage adds `/policy` or `/value` |
| `seed` | 0 | training seed |
| `log_every`, `val_every`, `save_every` | 50, 500, 1000 (queue: 500) | logging, validation and checkpoint intervals |
| `keep` | 2 | checkpoints that keep optimiser state; model weights stay for every step |
| `val_batches` | 8 | validation batches per check |
| `wandb`, `wandb_entity`, `wandb_project`, `wandb_mode`, `wandb_id` | on, `building-text`, `surgicalvla-k`, online, unset | tracking; `wandb_id` resumes a W&B run |
| `unit` | `sim units` | axis label in the validation figure |

## `data:`

| Key | Default | Meaning |
|---|---|---|
| `root` | `…/hf_surgvla/lerobot/<level>` | LeRobot export of the level |
| `labels` | `data_kvla/surgvla_<level>.pt` | self-derived labels from `scripts/kvla_labels.py` |
| `indicators` | `data_kvla/surgvla_<level>_indicators.pt` | advantage indicators; if missing, every frame is positive (precision SFT) |
| `image_keys` | `observation.image`, `observation.wrist_image` | camera streams (identical in SurgVLA) |
| `batch_size`, `num_workers`, `max_tokens` | 8, 4, 48 | loader and prompt length |
| `val_fraction`, `val_frames` | 0.05, 256 | held-out episodes and frames per validation |

## `model:`

| Key | Default | Meaning |
|---|---|---|
| `backbone`, `vlm_id`, `vlm_layers`, `image_size`, `state_dim` | `smolvlm`, SmolVLM2-500M-Video-Instruct, 16, 512, 7 | VLM and inputs |
| `vlm_mode` | `lora` | `frozen`, `lora` or `full` |
| `lora_rank`, `lora_alpha`, `lora_parts` | 32, 32, [text, vision] | adapters |
| `gradient_checkpointing` | false | on for full fine-tuning |

### `model.kvla:`

| Key | Default | Meaning |
|---|---|---|
| `action_dim`, `n_modes` | 10, 6 | Δp (3) + 6-D rotation (6) + gripper (1); motion modes |
| `expert_width`, `expert_layers`, `expert_heads` | 512, 6, 8 | action expert |
| `knowledge_insulation` | true | the expert reads the detached prefix |
| `heads_train_backbone` | false | heads read the detached prefix |
| `fast_aux`, `fast_coef`, `w_fast` | true, 8, 1.0 | action-token loss that trains the VLM |
| `indicator_dropout` | 0.3 | advantage indicator dropped to null |
| `kinematic_prior`, `prior_dropout`, `prior_tolerance`, `prior_min_scale` | true, 0.2, 0.02, 0.1 | KPFM source |
| `target_scale`, `sigma_min`, `nll_beta`, `w_target` | 0.1, 0.005, 0.5, 0.1 | target head and its uncertainty |
| `w_mode` | 0.05 | mode head |
| `classical_tokens`, `classical_masks` | true, 4 | classical vision tokens |
| `denoise_steps`, `cfg_beta` | 10, 1.0 | sampling |

## `optim:`

| Key | Default | Meaning |
|---|---|---|
| `steps`, `warmup` | 12000, 500 | schedule (cosine to 10% after warm-up) |
| `grad_accum` | 4 | 8 × 4 = 32 samples per step |
| `lr`, `lr_lora`, `lr_vlm` | 1e-4, 1e-4, 1e-5 | new modules, adapters, full VLM weights |
| `weight_decay`, `clip` | 1e-4, 1.0 | AdamW (0.9, 0.95) |

## `value:` and `recap:`

| Key | Default | Meaning |
|---|---|---|
| `value.bins` | 201 | distributional value support |
| `value.model` | 8 layers, LoRA r16 | value backbone |
| `value.optim.steps`, `warmup` | 4000, 200 | value training |
| `recap.n_step` | 10 | advantage horizon (one chunk) |
| `recap.top_fraction` | 0.4 | per-task share of frames marked positive |

## `eval:`

`suite` names the level; `episodes_per_task` 50, `denoise_steps`, `cfg_beta`, `safety` limits. The
rollout watcher takes its settings on the command line (`--tasks`, `--every`, `--seeds`,
`--n-exec` 10).
