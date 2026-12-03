#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
CKPT=outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000
STEPS=${STEPS:-1000}
LAYERS=${LAYERS:?space-separated VLM name patterns to unfreeze}
SEED=${SEED:-0}
LOG=evolution/logs/h002_s${SEED}.log
mkdir -p evolution/logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA H002: $*" >/dev/null 2>&1 || true; }
pats=$(python3 -c "import sys,json;print(json.dumps(sys.argv[1:]))" $LAYERS)
train() {
  local name=$1; shift
  say "→ train $name ($STEPS steps, seed $SEED)"
  pixi run -e dev python scripts/train.py --config evolution/configs/full_25k.yaml --repo_id lerobot/libero --pretrained "$CKPT" \
    run.steps=$STEPS run.seed=$SEED run.ckpt_dir=outputs/evo/$name/seed$SEED run.keep_last=1 \
    model.scheduler_decay_steps=$STEPS model.scheduler_warmup_steps=50 model.optimizer_lr=2.0e-5 model.scheduler_decay_lr=2.0e-6 \
    dataset.val_fraction=0.02 project.save_every=$STEPS project.val_every=$((STEPS / 2)) project.run_name=${name}_s$SEED \
    project.wandb_project=surgicalvla-evolution "$@" >> "$LOG" 2>&1 && say "✓ trained $name" || { say "⚠ train $name failed"; return 1; }
}
screen() {
  local name=$1
  say "→ rollout screen $name (seed 7002, horizon 50, 100 fresh layouts)"
  pixi run -e sim-eval python scripts/horizon_sweep.py run --policy outputs/evo/$name/seed$SEED/checkpoints/step_$STEPS \
    --name ${name}_s${SEED}_7002 --seeds 7002 --horizons 50 >> "$LOG" 2>&1 \
    && say "✓ $name: $(tr -d '\n ' < results/horizon_sweep/${name}_s${SEED}_7002/selection.json)" || say "⚠ screen $name failed"
}
train h002_control && screen h002_control
train h002_unfreeze "smolvla_moe.vlm_unfreeze=$pats" && screen h002_unfreeze
