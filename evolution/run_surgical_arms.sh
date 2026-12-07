#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=evolution/logs/iter11.log
CKPT=${CKPT:-outputs/libero_spatial/full_30k/seed0/checkpoints/step_30000}
CONFIG=${CONFIG:-evolution/configs/full_30k.yaml}
BASE=${BASE:-full_30k}
STEPS=${STEPS:-3000}
SCREEN_SEEDS=${SCREEN_SEEDS:-"7002 7003 7004"}
ARMS=${ARMS:-"s_ref s_mem s_mem_aug s_v3"}
LAGS=${LAGS:-"smolvla_moe.planner_memory_lags=[5,10,25,50]"}
mkdir -p evolution/logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter11: $*" >/dev/null 2>&1 || true; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SVLA_OBV_CONE=$PWD/analysis/orientation_cone_libero_spatial.json
screen() {
  local name=$1 ck=$2; shift 2
  local extra=(); for kv in "$@"; do extra+=(--policy-arg "$kv"); done
  pixi run -e sim-eval python scripts/horizon_sweep.py run --policy $ck --name ${name}_screen --seeds $SCREEN_SEEDS --horizons 10 "${extra[@]}" \
    >> evolution/logs/${name}.log 2>&1 \
    && say "✓ $name screen: $(tr -d '\n ' < results/horizon_sweep/${name}_screen/selection.json)" || say "⚠ $name screen failed"
}
arm() {
  local name=$1; shift
  local out=outputs/evo/$name/seed0
  say "→ train $name ($STEPS steps from $BASE) $*"
  if ! pixi run -e dev python scripts/train.py --config $CONFIG --repo_id lerobot/libero --pretrained "$CKPT" \
      run.steps=$STEPS run.seed=0 run.ckpt_dir=$out run.keep_last=1 run.fp32_trainable=true \
      model.scheduler_decay_steps=$STEPS model.scheduler_warmup_steps=100 model.optimizer_lr=2.0e-5 model.scheduler_decay_lr=2.0e-6 \
      dataset.val_fraction=0.02 project.save_every=$STEPS project.val_every=$((STEPS / 3)) \
      project.run_name=${name}_s0 project.wandb_project=surgicalvla-evolution "$@" >> evolution/logs/${name}.log 2>&1; then
    say "⚠ train $name failed"; return 1
  fi
  say "✓ $name trained; val fm_loss $(grep -E ',val/fm_loss,' $out/metrics.csv | tail -1 | cut -d, -f3)"
  screen $name $out/checkpoints/step_$STEPS
}
for a in $ARMS; do
  case $a in
    s_ref) say "→ screen full_30k (reference)"; screen s_ref $CKPT ;;
    s_mem) arm s_mem "$LAGS" ;;
    s_mem_aug) arm s_mem_aug "$LAGS" run.image_aug.enabled=true ;;
    r25c) arm r25c "$LAGS" ;;
    r25l) arm r25l "$LAGS" smolvla_moe.vlm_lora_rank=32 smolvla_moe.vlm_lora_alpha=32.0 "smolvla_moe.vlm_lora_parts=['text','vision']" run.batch_size=4 run.grad_accum=8 ;;
    c4) say "→ screen s_mem with consensus decoding N=4"; screen c4 outputs/evo/s_mem/seed0/checkpoints/step_3000 consensus_samples=4 ;;
    c8) say "→ screen s_mem with consensus decoding N=8"; screen c8 outputs/evo/s_mem/seed0/checkpoints/step_3000 consensus_samples=8 ;;
    e_mem) arm e_mem smolvla_moe.planner_memory_mode=event ;;
    s_film) arm s_film "$LAGS" smolvla_moe.lang_film=true ;;
    s_term) arm s_term "$LAGS" smolvla_moe.termination=true ;;
    s_bound) arm s_bound "$LAGS" smolvla_moe.orient_boundary=true ;;
    s_v3) arm s_v3 "$LAGS" run.image_aug.enabled=true smolvla_moe.lang_film=true smolvla_moe.termination=true smolvla_moe.orient_boundary=true ;;
  esac
done
say "✓ iter11 done"
