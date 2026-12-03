#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
CKPT=outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000
LOG=evolution/logs/iter01_queue.log
mkdir -p evolution/logs analysis/iter01
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
while pgrep -f run_iter01_screen.sh >/dev/null; do sleep 30; done
H=$(python3 -c "import json;print(json.load(open('results/horizon_sweep/full_s7002/selection.json'))['selected'])" 2>/dev/null || echo 10)
say "→ importance probe: 200 steps, lr 0, whole model trainable"
SVLA_IMPORTANCE_OUT=analysis/iter01/importance.json pixi run -e dev python scripts/train.py \
  --config evolution/configs/full_25k.yaml --repo_id lerobot/libero --pretrained "$CKPT" \
  run.steps=200 run.ckpt_dir=outputs/evo/importance_probe run.batch_size=8 run.grad_accum=1 \
  model.train_expert_only=false model.freeze_vision_encoder=false model.optimizer_lr=0.0 \
  project.save_every=1000000 project.val_every=1000000 project.run_name=iter01_importance_probe \
  project.wandb_project=surgicalvla-evolution >> "$LOG" 2>&1 && say "✓ importance probe done" || say "⚠ importance probe failed"
rm -rf outputs/evo/importance_probe/checkpoints
say "→ H004 screen: num_steps 20 at horizon $H, seed 7002"
pixi run -e sim-eval python scripts/horizon_sweep.py run --policy "$CKPT" --name h004_steps20_s7002 --seeds 7002 \
  --horizons "$H" --policy-arg num_steps=20 >> "$LOG" 2>&1 && say "✓ H004 done: $(tr -d '\n ' < results/horizon_sweep/h004_steps20_s7002/selection.json)" || say "⚠ H004 failed"
~/.local/bin/notify "SurgicalVLA iter01 queue finished: $(tail -1 "$LOG")" >/dev/null 2>&1 || true
