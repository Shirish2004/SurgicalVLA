#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter12.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter12: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SVLA_OBV_CONE=$PWD/analysis/orientation_cone_libero_spatial.json
say "→ screen full_25k (SAM3 version, reference for the revert decision)"
pixi run -e sim-eval python scripts/horizon_sweep.py run --policy outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000 \
  --name r25_screen --seeds 7002 7003 7004 --horizons 10 >> evolution/logs/r25.log 2>&1 \
  && say "✓ r25 screen: $(tr -d '\n ' < results/horizon_sweep/r25_screen/selection.json)" || say "⚠ r25 screen failed"
say "→ base optimisation: augmentation and language contrast on smolvla_30k"
ARMS="h008_aug h009_lang" evolution/run_iter08.sh
say "→ base optimisation: backbone depth and size"
evolution/run_iter09.sh
say "→ base optimisation: language FiLM and VLM LoRA"
evolution/run_iter10.sh
say "✓ iter12 done: compare in evolution/ledger.md, then promote"
