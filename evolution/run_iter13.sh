#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter12.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter13: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
[ -f results/horizon_sweep/r25_screen/selection.json ] && say "✓ r25 screen: $(tr -d '\n ' < results/horizon_sweep/r25_screen/selection.json)" || say "⚠ r25 screen missing"
say "→ single-factor SurgicalVLA arms on s_mem recipe"
ARMS="s_film s_term s_bound" evolution/run_iter11.sh
say "→ base optimisation: augmentation and language contrast on smolvla_30k"
ARMS="h008_aug h009_lang" evolution/run_iter08.sh
say "→ base optimisation: backbone depth and size"
evolution/run_iter09.sh
say "→ base optimisation: language FiLM and VLM LoRA"
evolution/run_iter10.sh
say "✓ iter13 chain done"
