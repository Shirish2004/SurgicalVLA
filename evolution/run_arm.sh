#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
CKPT=${CKPT:-outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000}
NAME=${NAME:?arm name}
STEPS=${STEPS:-1000}
SEED=${SEED:-0}
SCREEN_SEEDS=${SCREEN_SEEDS:-7002}
LOG=evolution/logs/${NAME}_s${SEED}.log
mkdir -p evolution/logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA $NAME: $*" >/dev/null 2>&1 || true; }
extra=()
[ -n "${LAYERS:-}" ] && extra+=("smolvla_moe.vlm_unfreeze=$(python3 -c "import sys,json;print(json.dumps(sys.argv[1:]))" $LAYERS)")
say "→ train $NAME ($STEPS steps, seed $SEED) ${LAYERS:+unfreeze: $LAYERS}"
pixi run -e dev python scripts/train.py --config evolution/configs/full_25k.yaml --repo_id lerobot/libero --pretrained "$CKPT" \
  run.steps=$STEPS run.seed=$SEED run.ckpt_dir=outputs/evo/$NAME/seed$SEED run.keep_last=1 \
  model.scheduler_decay_steps=$STEPS model.scheduler_warmup_steps=50 model.optimizer_lr=2.0e-5 model.scheduler_decay_lr=2.0e-6 \
  dataset.val_fraction=0.02 project.save_every=$STEPS project.val_every=$((STEPS / 2)) project.run_name=${NAME}_s$SEED \
  project.wandb_project=surgicalvla-evolution "${extra[@]}" "$@" >> "$LOG" 2>&1 || { say "⚠ train failed"; exit 1; }
say "✓ trained; val fm_loss $(grep -E ',val/fm_loss,' outputs/evo/$NAME/seed$SEED/metrics.csv | tail -1 | cut -d, -f3)"
tag=$(echo $SCREEN_SEEDS | tr ' ' '_')
pixi run -e sim-eval python scripts/horizon_sweep.py run --policy outputs/evo/$NAME/seed$SEED/checkpoints/step_$STEPS \
  --name ${NAME}_s${SEED}_$tag --seeds $SCREEN_SEEDS --horizons 50 >> "$LOG" 2>&1 \
  && say "✓ screen: $(tr -d '\n ' < results/horizon_sweep/${NAME}_s${SEED}_$tag/selection.json)" || say "⚠ screen failed"
