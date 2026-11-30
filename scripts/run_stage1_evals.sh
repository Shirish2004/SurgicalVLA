#!/usr/bin/env bash
# Stage-1 evaluation queue (2026-11-30), two lanes on one GPU:
#   train lane: matched SmolVLA SFT baselines (8k arm, then 25k matched to full_25k)
#   eval lane : canonical LeRobot Docker evaluations in priority order (one sim server at a time)
# Checkpoint rule (docs/eval_protocol.md): the final checkpoint of each fixed budget, nothing else.
# Re-runnable: finished training and evaluated (model, seed) pairs are skipped.
#   nohup bash scripts/run_stage1_evals.sh > results/plan/stage1_evals.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
SUITE=libero_spatial
SEEDS="1000 2000 3000"
B25=outputs/libero_spatial/smolvla_25k/seed0
N=~/.local/bin/notify
note() { echo "== $(date '+%F %T') $1"; [ -x "$N" ] && "$N" "$1" || true; }
mins() { echo $(( (SECONDS - $1) / 60 )); }
agg() { pixi run -e sim-eval python scripts/eval_libero_baseline.py aggregate --root "$1" 2>/dev/null | head -1; }
trained() { [ -e "$1/checkpoints/step_$2/model.safetensors" ]; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SMOLVLA_SET=(smolvla_moe.moe_variant=dense smolvla_moe.object_input=none smolvla_moe.aux_vision=false
    smolvla_moe.use_cot=false smolvla_moe.latent_cot=false smolvla_moe.cot_curriculum_steps=0 aux.cot_traces=false
    smolvla_moe.vlm_lora_rank=0 "smolvla_moe.vlm_lora_parts=['text']" smolvla_moe.orient_conditioning=none
    smolvla_moe.orient_object_axis=false smolvla_moe.anticipation=false smolvla_moe.subgoal=false
    smolvla_moe.indicators=false smolvla_moe.moe_symmetry_break=none run.seed=0 run.batch_size=16 run.grad_accum=2
    dataset.episodes=configs/data/libero_libero_spatial_episodes.json dataset.val_fraction=0.0 aux.sidecar_root=pseudolabels)

train_lane() {
    while pgrep -f "scripts/train.py" >/dev/null; do sleep 60; done
    local t=$SECONDS
    note "🚀 train smolvla arm (8k, matched to the 8k arms)"
    pixi run -e dev python scripts/benchmark.py ablate --suite $SUITE --arms smolvla --seeds 0 --steps 8000 --train-only \
        && note "✅ smolvla 8k trained in $(mins $t) min" || note "❌ smolvla 8k training failed"
    t=$SECONDS
    note "🚀 train smolvla 25k (matched to full_25k)"
    local resume=(); ls -d $B25/checkpoints/step_* >/dev/null 2>&1 && resume=(--resume latest)
    pixi run -e dev python scripts/train.py --config configs/benchmarks/libero/sft.yaml --repo_id lerobot/libero "${resume[@]}" \
        "${SMOLVLA_SET[@]}" run.ckpt_dir=$B25 run.steps=25000 model.scheduler_decay_steps=25000 project.save_every=5000 \
        hub.model_name=libero-spatial-smolvla-25k-s0 project.group=libero_spatial/smolvla_25k \
        project.run_name=libero_spatial-smolvla-25k-s0 project.job_type=sft \
        && note "✅ smolvla 25k trained in $(mins $t) min" || note "❌ smolvla 25k training failed"
}

ev() {  # name checkpoint out seeds [args for eval_libero_baseline.py]; REV=<hub revision>
    local name=$1 ck=$2 out=$3 seeds=$4; shift 4
    local t=$SECONDS extra=(); [ $# -gt 0 ] && extra=(-- "$@")
    note "🎯 eval $name (seeds $seeds)"
    if pixi run -e dev python scripts/benchmark.py eval --benchmark libero --checkpoint "$ck" --suites $SUITE \
            --seeds $seeds --out "$out" ${REV:+--revision "$REV"} "${extra[@]}"; then
        note "✅ $name in $(mins $t) min: $(agg "$out")"
    else
        note "❌ eval $name failed"
    fi
}
arm_ev() {  # arm: waits for its final 8k checkpoint while the train lane is alive
    local arm=$1 out=results/ablations/$SUITE/$1/seed0 run=outputs/ablations/$SUITE/$1/seed0
    [ -s "$out/summary.json" ] && return 0
    while ! trained $run 8000 && kill -0 "$TRAIN_LANE" 2>/dev/null; do sleep 120; done
    trained $run 8000 || { note "⏭ arm $arm has no step_8000; not evaluated"; return 1; }
    SVLA_EVAL_INSTRUMENT=1 ev "arm $arm" $run "$out" "$SEEDS"
}

eval_lane() {
    # the old stage-1 queue evaluates its last arm (full_dense_param_matched) on the same sim port
    while pgrep -f "run_stage1_queue.sh|benchmark.py ablate --suite libero_spatial --arms full_dense" >/dev/null; do sleep 60; done
    arm_ev full                                     # (a) matched pair, our side
    arm_ev smolvla                                  # (a) matched pair, baseline side
    arm_ev anticipate                               # (b) trained arms
    arm_ev subgoal
    arm_ev full_dense_param_matched
    SVLA_EVAL_INSTRUMENT=1 ev full_25k outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000 \
        results/libero/canonical/full "$SEEDS"
    SVLA_EVAL_INSTRUMENT=0 REV=a24f1f380461b665158d52acd140152c79e8b36d \
        ev smolvla_released lerobot/smolvla_libero results/libero/canonical/smolvla "$SEEDS"
    while ! trained $B25 25000 && kill -0 "$TRAIN_LANE" 2>/dev/null; do sleep 120; done
    trained $B25 25000 || note "⏭ smolvla_25k has no step_25000; not evaluated"
    trained $B25 25000 && SVLA_EVAL_INSTRUMENT=1 ev smolvla_25k $B25/checkpoints/step_25000 results/libero/canonical/smolvla_25k "$SEEDS"
    # (d) object-token usage probes on the main model (inference-time only)
    for p in zero shuffle; do
        SVLA_EVAL_INSTRUMENT=0 ev "full_25k obj_$p" outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000 \
            results/libero/canonical/probes/obj_$p "$SEEDS" --policy-arg object_token_ablation=$p
    done
}

note "▶ stage-1 evals queue started"
train_lane > results/plan/stage1_train_lane.log 2>&1 &
TRAIN_LANE=$!
eval_lane
wait
note "🏁 stage-1 evals queue finished"
