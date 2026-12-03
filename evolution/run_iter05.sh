#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter05.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter05: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done
say "→ re-trained SmolVLA control at horizon 10, canonical, seeds 1000 2000 3000"
H=10 MODELS="smolvla_30k=/media/protomate/Seagate/shirish/surgicalvla_outputs/libero_spatial/smolvla_30k/seed0/checkpoints/step_30000" evolution/run_confirm.sh
say "✓ iter05 done"
