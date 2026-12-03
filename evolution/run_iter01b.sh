#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
CKPT=outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000
LOG=evolution/logs/iter01b.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done
say "→ importance probe: 200 steps, lr 0, whole model trainable, batch 4"
SVLA_IMPORTANCE_OUT=analysis/iter01/importance.json pixi run -e dev python scripts/train.py \
  --config evolution/configs/full_25k.yaml --repo_id lerobot/libero --pretrained "$CKPT" \
  run.steps=200 run.ckpt_dir=outputs/evo/importance_probe run.batch_size=4 run.grad_accum=1 \
  model.train_expert_only=false model.freeze_vision_encoder=false model.optimizer_lr=1.0e-12 model.scheduler_decay_lr=1.0e-13 \
  project.save_every=1000000 project.val_every=1000000 project.run_name=iter01_importance_probe \
  project.wandb_project=surgicalvla-evolution >> "$LOG" 2>&1 || { say "⚠ importance probe failed"; exit 1; }
rm -rf outputs/evo/importance_probe/checkpoints
pixi run -e dev python tools/importance_report.py analysis/iter01/importance.json --out analysis/iter01/importance_groups.json \
  --fig reports/evolution/iter01/importance_taylor.pdf >> "$LOG" 2>&1
LAYERS=$(python3 -c "
import json
g=json.load(open('analysis/iter01/importance_groups.json'))
t=[k for k in g['ranked'] if k.startswith('vlm.text.L')][:4]
print(' '.join(f'text_model.layers.{int(k[-2:])}.' for k in t))")
say "✓ importance probe done; top VLM text layers: $LAYERS"
LAYERS="$LAYERS" evolution/run_h002.sh
say "✓ H002 finished"
~/.local/bin/notify "SurgicalVLA iter01b finished: $(tail -3 evolution/logs/h002_s0.log | grep -E '✓|⚠' | tail -2)" >/dev/null 2>&1 || true
