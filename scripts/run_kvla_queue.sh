#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/kvla/queue.log
mkdir -p outputs/kvla
note() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; command -v notify >/dev/null && notify "$*" || true; }
run() {
  local cfg=$1; shift
  note "→ start $cfg $*"
  if pixi run -e dev python scripts/train_kvla.py --config "$cfg" "$@" >>"$LOG" 2>&1; then
    note "✓ done $cfg $*"
  else
    note "⚠ failed $cfg $* (see $LOG)"
  fi
}
run configs/kvla/surgvla_level_21.yaml --stage policy
run configs/kvla/libero_spatial.yaml --stage policy
