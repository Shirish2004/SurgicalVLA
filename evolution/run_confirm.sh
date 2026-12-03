#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
H=${H:?horizon}
SEEDS=${SEEDS:-"1000 2000 3000"}
OUT=results/libero/canonical/evo
LOG=evolution/logs/confirm_h${H}.log
mkdir -p evolution/logs "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA: $*" >/dev/null 2>&1 || true; }
agg() { pixi run -e sim-eval python scripts/eval_libero_baseline.py aggregate --root "$1" 2>/dev/null | head -1; }
ev() {
  local name=$1 ck=$2; shift 2
  local t=$SECONDS
  say "→ confirm $name (horizon $H, seeds $SEEDS)"
  if pixi run -e dev python scripts/benchmark.py eval --benchmark libero --checkpoint "$ck" --suites libero_spatial \
       --seeds $SEEDS --out "$OUT/$name" ${REV:+--revision "$REV"} -- --policy-arg "n_action_steps=$H" "$@" >> "$LOG" 2>&1; then
    say "✓ $name in $(( (SECONDS - t) / 60 )) min: $(agg "$OUT/$name")"
  else
    say "⚠ $name failed"
  fi
}
for spec in ${MODELS:-full_25k smolvla_released}; do
  case $spec in
    full_25k) ev "full_25k_h$H" outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000 ;;
    smolvla_released) REV=a24f1f380461b665158d52acd140152c79e8b36d ev "smolvla_released_h$H" lerobot/smolvla_libero ;;
    *=*) ev "${spec%%=*}_h$H" "${spec#*=}" ;;
  esac
done
