#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=evolution/logs/iter12.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter18: $*" >/dev/null 2>&1 || true; }
[ -n "${WAIT_PID:-}" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
say "→ VLM LoRA r32 at micro-batch 8 (16 ran out of memory)"
ARMS="a_lora32s" evolution/run_iter10.sh
say "✓ iter18 chain done"
