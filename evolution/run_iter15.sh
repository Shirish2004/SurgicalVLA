#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter12.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter15: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
say "→ H015a consensus decoding screens and H015c event-keyed memory"
ARMS="c4 c8 e_mem" evolution/run_surgical_arms.sh
say "→ r25c: SAM3 version (full_25k) + same 3k FP32 continuation, matched to s_mem"
CKPT=outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000 CONFIG=evolution/configs/full_25k.yaml BASE=full_25k \
  LAGS="run.seed=0" ARMS="r25c" evolution/run_surgical_arms.sh
say "→ base optimisation: augmentation and language contrast on smolvla_30k"
ARMS="h008_aug h009_lang" evolution/run_iter08.sh
say "→ base optimisation: backbone depth and size"
evolution/run_iter09.sh
say "→ base optimisation: language FiLM and VLM LoRA"
evolution/run_iter10.sh
say "✓ iter15 chain done"
