#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
CKPT=outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000
LOG=evolution/logs/iter01_screen.log
mkdir -p evolution/logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
say "→ iter01 screen: horizon 10 vs 50 on fresh layouts, seed 7002, $CKPT"
pixi run -e sim-eval python scripts/horizon_sweep.py run --policy "$CKPT" --name full_s7002 --seeds 7002 --horizons 10 50 >> "$LOG" 2>&1 \
  && say "✓ screen done: $(tr -d '\n ' < results/horizon_sweep/full_s7002/selection.json)" \
  || say "⚠ screen failed"
~/.local/bin/notify "SurgicalVLA iter01 screen finished: $(tail -1 "$LOG")" >/dev/null 2>&1 || true
