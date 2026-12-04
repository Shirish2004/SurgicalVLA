#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter08.log
CKPT=outputs/libero_spatial/smolvla_30k/seed0/checkpoints/step_30000
STEPS=${STEPS:-3000}
SCREEN_SEEDS=${SCREEN_SEEDS:-"7002 7003 7004"}
ARMS=${ARMS:-"h007_fp32 h008_aug h009_lang"}
mkdir -p evolution/logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter08: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
arm() {
  local name=$1; shift
  local out=outputs/evo/$name/seed0
  say "→ train $name ($STEPS steps from smolvla_30k)"
  if ! pixi run -e dev python scripts/train.py --config evolution/configs/smolvla_30k.yaml --repo_id lerobot/libero --pretrained "$CKPT" \
      run.steps=$STEPS run.seed=0 run.ckpt_dir=$out run.keep_last=1 run.fp32_trainable=true \
      model.scheduler_decay_steps=$STEPS model.scheduler_warmup_steps=100 model.optimizer_lr=2.0e-5 model.scheduler_decay_lr=2.0e-6 \
      dataset.val_fraction=0.02 project.save_every=$STEPS project.val_every=$((STEPS / 3)) project.run_name=${name}_s0 \
      project.wandb_project=surgicalvla-evolution "$@" >> evolution/logs/${name}.log 2>&1; then
    say "⚠ train $name failed"; return 1
  fi
  say "✓ $name trained; val fm_loss $(grep -E ',val/fm_loss,' $out/metrics.csv | tail -1 | cut -d, -f3)"
  pixi run -e sim-eval python scripts/horizon_sweep.py run --policy $out/checkpoints/step_$STEPS --name ${name}_screen \
    --seeds $SCREEN_SEEDS --horizons 10 >> evolution/logs/${name}.log 2>&1 \
    && say "✓ $name screen: $(tr -d '\n ' < results/horizon_sweep/${name}_screen/selection.json)" || say "⚠ $name screen failed"
}
for a in $ARMS; do
  case $a in
    h007_fp32) arm h007_fp32 ;;
    h008_aug) arm h008_aug run.image_aug.enabled=true ;;
    h009_lang) arm h009_lang run.image_aug.enabled=true smolvla_moe.lang_contrast_weight=0.1 ;;
    h010_term) arm h010_term run.image_aug.enabled=true smolvla_moe.termination=true ;;
    h011_bound) arm h011_bound run.image_aug.enabled=true smolvla_moe.orient_boundary=true ;;
  esac
done
say "✓ iter08 done"
