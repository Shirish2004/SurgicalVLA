#!/usr/bin/env bash
# LIBERO-Spatial on LeRobot's canonical Docker image: released SmolVLA and our full model,
# same seeds and init states as the local-stack runs, so both stacks can be paired.
#   nohup bash scripts/run_p0_canonical.sh > results/plan/p0_canonical.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"1000 2000"}
FULL=${FULL:-outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000}
OUT=${OUT:-results/libero/canonical}
N=~/.local/bin/notify
note() { echo "== $(date '+%F %T') $1"; [ -x "$N" ] && "$N" "$1" || true; }
run() {
    local name=$1 ckpt=$2 rev=$3; shift 3
    note "🚀 canonical $name"
    local t0=$SECONDS
    if env "$@" pixi run -e dev python scripts/benchmark.py eval --benchmark libero --checkpoint "$ckpt" \
        ${rev:+--revision "$rev"} --suites libero_spatial --seeds $SEEDS --out "$OUT/$name"; then
        note "✅ canonical $name in $(( (SECONDS - t0) / 60 )) min: $(pixi run -e sim-eval python scripts/eval_libero_baseline.py aggregate --root "$OUT/$name" | head -1)"
    else
        note "❌ canonical $name failed"
    fi
}
run smolvla lerobot/smolvla_libero a24f1f380461b665158d52acd140152c79e8b36d SVLA_EVAL_INSTRUMENT=0
run full "$FULL" "" SVLA_EVAL_INSTRUMENT=1
