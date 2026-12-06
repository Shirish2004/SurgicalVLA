#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter09.log
STEPS=${STEPS:-6000}
SCREEN_SEEDS=${SCREEN_SEEDS:-"7002 7003 7004"}
ARMS=${ARMS:-"b500_16 b500_32 b2200_12"}
mkdir -p evolution/logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter09: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_CACHE=${HF_HUB_CACHE:-$PWD/models/hf_hub}
arm() {
  local name=$1; shift
  local out=outputs/evo/$name/seed0
  say "→ train $name from scratch ($STEPS steps) $*"
  if ! pixi run -e dev python scripts/train.py --config evolution/configs/smolvla_30k.yaml --repo_id lerobot/libero \
      run.steps=$STEPS run.seed=0 run.ckpt_dir=$out run.keep_last=1 run.fp32_trainable=true run.image_aug.enabled=true \
      model.scheduler_decay_steps=$STEPS dataset.val_fraction=0.02 project.save_every=$STEPS project.val_every=$((STEPS / 3)) \
      project.run_name=${name}_s0 project.wandb_project=surgicalvla-evolution "$@" >> evolution/logs/${name}.log 2>&1; then
    say "⚠ train $name failed"; return 1
  fi
  say "✓ $name trained; val fm_loss $(grep -E ',val/fm_loss,' $out/metrics.csv | tail -1 | cut -d, -f3)"
  pixi run -e sim-eval python scripts/horizon_sweep.py run --policy $out/checkpoints/step_$STEPS --name ${name}_screen \
    --seeds $SCREEN_SEEDS --horizons 10 >> evolution/logs/${name}.log 2>&1 \
    && say "✓ $name screen: $(tr -d '\n ' < results/horizon_sweep/${name}_screen/selection.json)" || say "⚠ $name screen failed"
}
for a in $ARMS; do
  case $a in
    b500_16) arm b500_16 ;;
    b500_32) arm b500_32 model.num_vlm_layers=32 ;;
    b500_16_s1) arm b500_16_s1 run.seed=1 ;;
    b2200_12m_s1) arm b2200_12m_s1 model.vlm_model_name=HuggingFaceTB/SmolVLM2-2.2B-Instruct model.num_vlm_layers=12 run.batch_size=2 run.grad_accum=16 run.seed=1 ;;
    b2200_12m) arm b2200_12m model.vlm_model_name=HuggingFaceTB/SmolVLM2-2.2B-Instruct model.num_vlm_layers=12 run.batch_size=2 run.grad_accum=16 ;;
    b2200_12s) arm b2200_12s model.vlm_model_name=HuggingFaceTB/SmolVLM2-2.2B-Instruct model.num_vlm_layers=12 run.batch_size=4 run.grad_accum=8 ;;
    b2200_12) arm b2200_12 model.vlm_model_name=HuggingFaceTB/SmolVLM2-2.2B-Instruct model.num_vlm_layers=12 run.batch_size=8 run.grad_accum=4 ;;
  esac
done
say "✓ iter09 done"
