#!/usr/bin/env bash
# Canonical LIBERO-Spatial evaluation of the 30k matched pair (trained remotely, scripts/run_remote_30k.sh),
# the third seed of the released SmolVLA reference, and test-time probes on the full model.
# Final checkpoints only (docs/eval_protocol.md). Re-runnable: evaluated (model, seed) pairs are skipped.
#   nohup bash scripts/run_eval_30k.sh > results/plan/eval_30k.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
SUITE=libero_spatial
SEEDS="1000 2000 3000"
PROBE_SEEDS=${PROBE_SEEDS:-"1000 2000"}   # probes pair with the full model on these seeds only
FULL=outputs/libero_spatial/full_30k/seed0/checkpoints/step_30000
BASE=outputs/libero_spatial/smolvla_30k/seed0/checkpoints/step_30000
OUT=results/libero/canonical
N=~/.local/bin/notify
note() { echo "== $(date '+%F %T') $1"; [ -x "$N" ] && "$N" "$1" || true; }
agg() { pixi run -e sim-eval python scripts/eval_libero_baseline.py aggregate --root "$1" 2>/dev/null | head -1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ev() {  # name checkpoint out [args for eval_libero_baseline.py]; REV=<hub revision>, S=<seeds>
    local name=$1 ck=$2 out=$3; shift 3
    local t=$SECONDS extra=(); [ $# -gt 0 ] && extra=(-- "$@")
    note "🎯 eval $name"
    if pixi run -e dev python scripts/benchmark.py eval --benchmark libero --checkpoint "$ck" --suites $SUITE \
            --seeds ${S:-$SEEDS} --out "$out" ${REV:+--revision "$REV"} "${extra[@]}"; then
        note "✅ $name in $(( (SECONDS - t) / 60 )) min: $(agg "$out")"
    else
        note "❌ eval $name failed"
    fi
}

for ck in $FULL $BASE; do
    [ -e "$ck/model.safetensors" ] || { note "❌ $ck missing (download it from the remote first)"; exit 1; }
done
SVLA_EVAL_INSTRUMENT=1 ev full_30k $FULL $OUT/full_30k
SVLA_EVAL_INSTRUMENT=1 ev smolvla_30k $BASE $OUT/smolvla_30k
SVLA_EVAL_INSTRUMENT=0 REV=a24f1f380461b665158d52acd140152c79e8b36d ev smolvla_released lerobot/smolvla_libero $OUT/smolvla
for spec in obj_zero:object_token_ablation=zero obj_shuffle:object_token_ablation=shuffle \
            latent_drop:latent_cot_ablation=drop planner_zero:planner_ablation=zero orient_zero:orient_ablation=zero \
            moe_random:moe_routing_ablation=random; do
    S=$PROBE_SEEDS SVLA_EVAL_INSTRUMENT=0 ev "probe ${spec%%:*}" $FULL $OUT/probes/${spec%%:*} --policy-arg "${spec#*:}"
done
python3 paper/make_main_numbers.py && pixi run -e dev python paper/fig_per_task.py
(cd paper && latexmk -pdf -outdir=build_main main.tex > /dev/null 2>&1) || note "⚠️ main.tex did not build"
note "🏁 30k evaluation finished"
