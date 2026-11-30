#!/usr/bin/env bash
# Preliminary-results pipeline: every training run first, then every evaluation (instrumented, with
# videos), then figures, tables and paired comparisons. Replaces run_stage1_queue.sh + run_full_lora.sh.
#   nohup bash scripts/run_prelim_pipeline.sh > results/plan/prelim_pipeline.log 2>&1 &
# Safe to re-run: finished training and evaluated seeds are skipped, interrupted training resumes.
set -u
cd "$(dirname "$0")/.."
SUITE=libero_spatial
ARMS=${ARMS:-"full anticipate subgoal orient_both full_dense_param_matched"}
LORA=${LORA:-outputs/libero_spatial/full_lora_25k/seed0}
RL=${RL:-outputs/libero_spatial/full_lora_25k_rl/seed0}
FULL25K=outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000
RL_HOURS=${RL_HOURS:-6}
SEEDS="1000 2000 3000"
REPORT=results/prelim
N=~/.local/bin/notify
note() { echo "== $(date '+%F %T') $1"; [ -x "$N" ] && "$N" "$1" || true; }
mins() { echo $(( (SECONDS - $1) / 60 )); }
agg() { pixi run -e sim-eval python scripts/eval_libero_baseline.py aggregate --root "$1" 2>/dev/null | head -1; }
export SVLA_EVAL_INSTRUMENT=1

# ---- hand-over from the old queue: stop its launchers, keep the training it started running
for pat in "bash scripts/run_stage1_queue.sh" "run_full_lora.sh" "scripts/benchmark.py ablate"; do
    pgrep -f "$pat" | grep -vx "$$" | xargs -r kill -9 2>/dev/null
done
rm -f results/plan/HOLD_STAGE1
while pgrep -f "scripts/train.py" >/dev/null; do sleep 60; done

# ---- 1. training
note "🚀 prelim training: arms [$ARMS] (8k), full+LoRA 25k, then ReinFlow-GRPO (${RL_HOURS} h cap)"
t0=$SECONDS
if pixi run -e dev python scripts/benchmark.py ablate --suite $SUITE --arms $ARMS --seeds 0 --steps 8000 --train-only; then
    note "✅ arms trained in $(mins $t0) min"
else
    note "❌ some arm failed to train (see log); continuing"
fi

t0=$SECONDS
mapfile -t OV < <(grep -v '^\s*$' configs/benchmarks/libero/full_lora_overrides.txt)
if pixi run -e dev python scripts/benchmark.py train sft --benchmark libero --out "$LORA" --resume -- "${OV[@]}"; then
    note "✅ full+LoRA trained in $(mins $t0) min"
else
    note "❌ full+LoRA training failed after $(mins $t0) min"
fi

RLCFG=(configs/benchmarks/libero/rl.yaml checkpoint="$LORA" "env.val_suites=[$SUITE]" project.wandb_mode=online)
t0=$SECONDS
if [ ! -d "$RL/final" ] && pixi run -e sim-eval python scripts/train_reinflow_grpo.py --config "${RLCFG[@]}" \
        run.iters=1 run.val_every=1000 run.save_every=1000 hub.push=false project.wandb_mode=offline \
        run.out_dir=outputs/_sanity/rl_smoke project.run_name=rl_smoke; then
    note "✅ RL smoke iteration in $(mins $t0) min; ReinFlow-GRPO from $LORA (cap ${RL_HOURS} h)"
    t0=$SECONDS
    resume=(); [ -f "$RL/rl_state.pt" ] && resume=(run.resume=true)
    timeout --signal=INT --kill-after=15m "${RL_HOURS}h" pixi run -e sim-eval python scripts/train_reinflow_grpo.py --config "${RLCFG[@]}" \
        run.out_dir="$RL" run.save_every=10 run.val_every=25 hub.model_name=libero-spatial-full-lora-rl-s0 \
        project.run_name=libero_spatial-full_lora-rl-s0 "${resume[@]}"
    code=$?
    note "$([ $code = 0 ] && echo ✅ || echo ⏹) RL stopped after $(mins $t0) min (exit $code); newest: $(ls -d $RL/final $RL/step_* 2>/dev/null | tail -1)"
elif [ ! -d "$RL/final" ]; then
    note "❌ RL smoke iteration failed; RL skipped (see log)"
fi

# ---- 2. evaluation (only after all training), one model at a time
ev() {  # name checkpoint out [seeds] [revision]
    local t=$SECONDS
    note "🎯 eval $1"
    if pixi run -e dev python scripts/benchmark.py eval --benchmark libero --checkpoint "$2" --suites $SUITE \
            --seeds ${4:-$SEEDS} --out "$3" ${5:+--revision "$5"}; then
        note "✅ $1 in $(mins $t) min: $(agg "$3")"
    else
        note "❌ eval $1 failed"
    fi
}
ev full_lora_25k "$LORA" results/libero/full_lora_25k
ls -d "$RL"/final "$RL"/step_* >/dev/null 2>&1 && ev full_lora_25k_rl "$RL" results/libero/full_lora_25k_rl
t0=$SECONDS
note "🎯 eval arms [$ARMS]"
pixi run -e dev python scripts/benchmark.py ablate --suite $SUITE --arms $ARMS --seeds 0 --steps 8000 --eval-only
for a in $ARMS; do echo "   $a: $(agg results/ablations/$SUITE/$a/seed0)"; done
note "✅ arms evaluated in $(mins $t0) min"
ev full_25k "$FULL25K" results/libero/canonical/full
SVLA_EVAL_INSTRUMENT=0 ev smolvla_seed3000 lerobot/smolvla_libero results/libero/canonical/smolvla 3000 \
    a24f1f380461b665158d52acd140152c79e8b36d

# ---- 3. figures, tables, selected videos, paired comparisons
mkdir -p $REPORT
roots=(results/libero/full_lora_25k results/libero/full_lora_25k_rl results/libero/canonical/full results/libero/canonical/smolvla)
for a in $ARMS; do roots+=(results/ablations/$SUITE/$a/seed0); done
for r in "${roots[@]}"; do
    [ -s "$r/summary.json" ] && pixi run -e dev python scripts/eval_report.py --root "$r" || echo "# no report for $r"
done
cmp() { [ -s "$1/summary.json" ] && [ -s "$2/summary.json" ] && \
    pixi run -e dev python scripts/compare_arms.py "$1" "$2" --out "$REPORT/$3.json"; }
cmp results/libero/canonical/smolvla results/libero/full_lora_25k full_lora_vs_smolvla
cmp results/libero/canonical/smolvla results/libero/canonical/full full25k_vs_smolvla
cmp results/libero/canonical/full results/libero/full_lora_25k full_lora_vs_full25k
cmp results/libero/full_lora_25k results/libero/full_lora_25k_rl rl_vs_full_lora
for a in $ARMS; do [ "$a" = full ] || cmp results/ablations/$SUITE/full/seed0 results/ablations/$SUITE/$a/seed0 "${a}_vs_full"; done
pixi run -e dev python scripts/collect_results.py && pixi run -e dev python scripts/make_figures.py
{
    echo "# Preliminary results ($(date '+%F %T'))"
    echo; echo "| model | success (LIBERO-Spatial) |"; echo "|---|---|"
    for r in "${roots[@]}"; do echo "| ${r#results/} | $(agg "$r") |"; done
    echo; echo "Horizon sweep: $(tr -d '\n ' < results/horizon_sweep/full/selection.json 2>/dev/null)"
    echo; echo "Paired comparisons: $REPORT/*.json; per-model figures, tables, videos_selected/ under each root;"
    echo "arm figures and tables: results/figures, results/tables."
} > $REPORT/summary.md
note "🏁 prelim pipeline finished: $REPORT/summary.md"
