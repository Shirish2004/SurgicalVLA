#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
LOG=evolution/logs/iter10.log
STEPS=${STEPS:-6000}
SCREEN_SEEDS=${SCREEN_SEEDS:-"7002 7003 7004"}
ARMS=${ARMS:-"a_langfilm a_lora32"}
mkdir -p evolution/logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter10: $*" >/dev/null 2>&1 || true; }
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
    a_langfilm) arm a_langfilm smolvla_moe.lang_film=true ;;
    a_lora32s_s1) arm a_lora32s_s1 smolvla_moe.vlm_lora_rank=32 smolvla_moe.vlm_lora_alpha=32.0 "smolvla_moe.vlm_lora_parts=['text','vision']" run.batch_size=8 run.grad_accum=4 run.seed=1 ;;
    a_lora32s) arm a_lora32s smolvla_moe.vlm_lora_rank=32 smolvla_moe.vlm_lora_alpha=32.0 "smolvla_moe.vlm_lora_parts=['text','vision']" run.batch_size=8 run.grad_accum=4 ;;
    a_lora32) arm a_lora32 smolvla_moe.vlm_lora_rank=32 smolvla_moe.vlm_lora_alpha=32.0 "smolvla_moe.vlm_lora_parts=['text','vision']" ;;
    a_fullvlm) arm a_fullvlm model.train_expert_only=false model.freeze_vision_encoder=false run.batch_size=8 run.grad_accum=4 ;;
  esac
done
say "✓ iter10 done"
