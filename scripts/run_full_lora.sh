#!/usr/bin/env bash
# After the orientation cache: the full model (every component + VLM LoRA) on LIBERO-Spatial, its canonical
# evaluation, then release of the Stage-1 queue (results/plan/HOLD_STAGE1).
#   touch results/plan/HOLD_STAGE1; nohup bash scripts/run_full_lora.sh > results/plan/full_lora.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-outputs/libero_spatial/full_lora_25k/seed0}
NAME=${NAME:-full_lora_25k}
OVERRIDES=${OVERRIDES:-configs/benchmarks/libero/full_lora_overrides.txt}
HOLD=results/plan/HOLD_STAGE1
N=~/.local/bin/notify
note() { echo "== $(date '+%F %T') $1"; [ -x "$N" ] && "$N" "$1" || true; }

while pgrep -f run_orient_cache.sh >/dev/null; do sleep 60; done
if ! grep -q "✅ orientation cache" results/plan/orient_cache.log; then
    note "❌ full+LoRA training not started: the orientation cache did not complete (results/plan/orient_cache.log)"
    exit 1
fi
while pgrep -f "run_p0_canonical.sh|horizon_sweep.py" >/dev/null; do sleep 60; done

note "🚀 full+LoRA training: $OUT"
t0=$SECONDS
mapfile -t OV < <(grep -v '^\s*$' "$OVERRIDES")
if ! pixi run -e dev python scripts/benchmark.py train sft --benchmark libero --out "$OUT" --resume -- "${OV[@]}"; then
    note "❌ full+LoRA training failed after $(( (SECONDS - t0) / 60 )) min (re-run this script to resume)"
    exit 1
fi
note "✅ full+LoRA trained in $(( (SECONDS - t0) / 60 )) min"

t0=$SECONDS
if SVLA_EVAL_INSTRUMENT=1 pixi run -e dev python scripts/benchmark.py eval --benchmark libero --checkpoint "$OUT" \
    --suites libero_spatial --seeds 1000 2000 3000 --name "$NAME"; then
    note "✅ $NAME evaluated in $(( (SECONDS - t0) / 60 )) min: $(pixi run -e sim-eval python scripts/eval_libero_baseline.py aggregate --root results/libero/$NAME | head -1)"
else
    note "❌ $NAME evaluation failed"
fi
rm -f "$HOLD"
note "▶ stage-1 queue released"
