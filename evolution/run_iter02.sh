#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter02.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter02: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done
say "→ H005: unfreeze SigLIP layers 3-6"
LAYERS="vision_model.encoder.layers.3. vision_model.encoder.layers.4. vision_model.encoder.layers.5. vision_model.encoder.layers.6." \
  NAME=h005_siglip evolution/run_arm.sh
say "✓ H005 finished"
say "→ confirm baseline full_25k at horizon 50 in the canonical simulator (seeds 1000 2000 3000)"
H=50 MODELS=full_25k evolution/run_confirm.sh
say "→ horizon retest: full_25k h10 vs h50 on 300 more fresh layouts (seeds 7003-7005)"
pixi run -e sim-eval python scripts/horizon_sweep.py run --policy outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000 \
  --name full_s7003_7005 --seeds 7003 7004 7005 --horizons 10 50 >> "$LOG" 2>&1 \
  && say "✓ horizon retest: $(tr -d '\n ' < results/horizon_sweep/full_s7003_7005/selection.json)" || say "⚠ horizon retest failed"
