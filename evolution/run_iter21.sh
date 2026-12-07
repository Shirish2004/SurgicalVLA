#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=evolution/logs/iter12.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter21: $*" >/dev/null 2>&1 || true; }
[ -n "${WAIT_PID:-}" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
say "→ r25l: SurgicalVLA (full_25k) + VLM LoRA r32, 3k FP32 steps, matched to r25c"
CKPT=outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000 CONFIG=evolution/configs/full_25k.yaml BASE=full_25k \
  LAGS="run.seed=0" ARMS="r25l" evolution/run_surgical_arms.sh
say "→ SmolVLM2-2.2B second training seed"
ARMS="b2200_12m_s1" evolution/run_iter09.sh
say "✓ iter21 chain done"
