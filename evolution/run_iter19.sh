#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=evolution/logs/iter12.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter19: $*" >/dev/null 2>&1 || true; }
[ -n "${WAIT_PID:-}" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
say "→ second training seed for the backbone comparison (b500_16 vs b2200_12m)"
ARMS="b500_16_s1 b2200_12m_s1" evolution/run_iter09.sh
say "✓ iter19 chain done"
