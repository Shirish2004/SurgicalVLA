#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=evolution/logs/iter12.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter16: $*" >/dev/null 2>&1 || true; }
say "→ base optimisation: SmolVLM2-2.2B at micro-batch 4 (batch 8 ran out of memory)"
ARMS="b2200_12s" evolution/run_iter09.sh
say "→ base optimisation: VLM LoRA r32"
ARMS="a_lora32" evolution/run_iter10.sh
say "✓ iter16 chain done"
