# SurgicalVLA

A Vision-Language-Action model for precise surgical manipulation (instrument handover, gauze and
needle handling, clipping, placement), evaluated in simulation on surgical benchmarks.

> **Scope (2026-12-14).** The project works on surgical benchmarks only. LIBERO, LIBERO-Plus and
> VLABench were dropped; the earlier LIBERO phase is kept as an archive (`evolution/`,
> `reports/evolution/`) because its findings shaped the current model. The legacy LIBERO code
> (`configs/benchmarks/`, `scripts/benchmark.py`, the SmolVLA-MoE model in `src/surgicalvla/modules/`)
> is still in the tree but is not maintained.
>
> **Status.** SurgicalVLA-K is built and in its first training runs on SurgVLA-Bench. No benchmark
> number exists yet, so nothing here is a claim.

## Model: SurgicalVLA-K

![Fig. 1. SurgicalVLA-K](docs/fig/surgicalvla_k.svg)

Our own VLA, built from the design principles of π0/π0.5/π0.6 and SmolVLA (`src/surgicalvla/kvla/`):

| Part | What it does |
|---|---|
| SmolVLM2-500M backbone, 16 layers | vision-language prefix; LoRA r32 on vision and text, or full fine-tuning |
| Knowledge-insulated action expert | 6 blocks, cross-attention to the detached prefix; the VLM learns only from a discrete action-token loss |
| Kinematic-prior flow matching (KPFM) | the flow starts from a minimum-jerk SE(3) path toward a target the model predicts, weighted by its own uncertainty |
| Label-free heads | target pose with uncertainty, motion mode, both derived from the demonstrations themselves |
| Classical tokens and safety filter | image moments and specular masks as tokens; step clamp, workspace box, keep-out sphere, orientation cone, RCM check on the output |
| RECAP learning from experience | distributional value model, advantage-conditioned policy, classifier-free guidance |

Architecture and figures: [`docs/architecture.md`](docs/architecture.md). Training method:
[`docs/kvla_training.md`](docs/kvla_training.md). Full plan: [`docs/sota_plan.md`](docs/sota_plan.md).

## Benchmarks

| Benchmark | Role | Status |
|---|---|---|
| SurgVLA-Bench (SurRoL, 8 tasks in 3 levels) | primary | simulator installed; training on levels 2-1, 1, 3 |
| HandoverSim, R2HandoverSim | handover | planned |
| SurgicAI, ORBIT-Surgical | secondary | conditional |
| ScrubBench (own, Isaac Sim 6.2) | own benchmark | plan: [`docs/sat_bench_plan.md`](docs/sat_bench_plan.md) |

## Install (pixi)

```bash
pixi install -e dev       # training and evaluation (Python 3.13, LeRobot, PyTorch)
pixi install -e libero    # simulator side (Python 3.10): SurRoL / PyBullet for SurgVLA-Bench
```

The SurgVLA checkout and the LeRobot export of its dataset are expected at
`/media/protomate/Seagate/shirish/surgical_bench/` (override the checkout with `SURGVLA_ROOT`).

## Train and evaluate

```bash
# self-derived labels (targets, modes, returns) for one level
pixi run -e dev python scripts/kvla_labels.py --schema surgvla \
  --root /media/protomate/Seagate/shirish/surgical_bench/hf_surgvla/lerobot/level_21 \
  --horizon 10 --out data_kvla/surgvla_level_21.pt

# train the policy (precision SFT stage)
pixi run -e dev python scripts/train_kvla.py --config configs/kvla/surgvla_level_21.yaml --stage policy

# roll out every 500-step checkpoint in SurRoL and store videos offline
pixi run -e dev python scripts/kvla_rollout_watch.py --run outputs/kvla/surgvla_level_21/seed0/policy \
  --level level_21 --tasks T2-1

# the whole surgical queue, detached
setsid nohup scripts/run_kvla_queue.sh &
```

Evaluation protocol: [`docs/evaluation.md`](docs/evaluation.md). Configs: [`docs/configs.md`](docs/configs.md).
Known limitations: [`docs/limitations.md`](docs/limitations.md).

## Constraints

GPU use stays below 90% through `surgicalvla.governor` in every loop; each volume keeps at least
10% free; auxiliary supervision is label-free; released components must allow commercial use. The
SurgVLA dataset has no licence yet: see [`docs/surgvla_permission_request.md`](docs/surgvla_permission_request.md).
