#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=evolution/logs/iter12.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter20: $*" >/dev/null 2>&1 || true; }
say "→ second training seed: base, VLM LoRA r32, then SmolVLM2-2.2B"
ARMS="b500_16_s1" evolution/run_iter09.sh
ARMS="a_lora32s_s1" evolution/run_iter10.sh
ARMS="b2200_12m_s1" evolution/run_iter09.sh
say "✓ iter20 chain done"
