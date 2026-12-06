#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=evolution/logs/iter12.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter17: $*" >/dev/null 2>&1 || true; }
[ -n "${WAIT_PID:-}" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
say "→ SmolVLM2-2.2B at micro-batch 2 (4 and 8 ran out of memory)"
ARMS="b2200_12m" evolution/run_iter09.sh
say "✓ iter17 chain done"
