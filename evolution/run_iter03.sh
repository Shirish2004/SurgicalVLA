#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter03.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter03: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done
say "→ H006 horizon retest: full_25k h10 vs h50, seeds 7003-7005"
pixi run -e sim-eval python scripts/horizon_sweep.py run --policy outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000 \
  --name full_s7003_7005 --seeds 7003 7004 7005 --horizons 10 50 >> "$LOG" 2>&1 \
  && say "✓ H006: $(tr -d '\n ' < results/horizon_sweep/full_s7003_7005/selection.json)" || say "⚠ H006 failed"
say "→ confirm baseline full_25k at horizon 50, canonical simulator"
H=50 MODELS=full_25k evolution/run_confirm.sh
say "✓ iter03 done"
