#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter04.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter04: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done
say "→ matched canonical comparison at horizon 10: full_25k and released SmolVLA, seeds 1000 2000 3000"
H=10 MODELS="full_25k smolvla_released" evolution/run_confirm.sh
say "→ full_25k at horizon 50, canonical (released SmolVLA at 50 already measured)"
H=50 MODELS=full_25k evolution/run_confirm.sh
say "→ H006 horizon retest on fresh layouts, seeds 7003-7005"
pixi run -e sim-eval python scripts/horizon_sweep.py run --policy outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000 \
  --name full_s7003_7005 --seeds 7003 7004 7005 --horizons 10 50 >> "$LOG" 2>&1 \
  && say "✓ H006: $(tr -d '\n ' < results/horizon_sweep/full_s7003_7005/selection.json)" || say "⚠ H006 failed"
say "✓ iter04 done"
