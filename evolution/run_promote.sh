#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
NAME=${NAME:?promotion name}
FLAGS=${FLAGS:-}
SUITES=${SUITES:-"spatial"}
STEPS=${STEPS:-30000}
H=${H:-10}
SEEDS=${SEEDS:-"1000 2000 3000"}
LOG=evolution/logs/promote_${NAME}.log
mkdir -p evolution/logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA promote $NAME: $*" >/dev/null 2>&1 || true; }
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SVLA_OBV_CONE=${SVLA_OBV_CONE:-$PWD/analysis/orientation_cone_libero_spatial.json}
for s in $SUITES; do
  suite=libero_$s; [ "$s" = long ] && suite=libero_10
  eps=configs/data/libero_${suite}_episodes.json
  out=outputs/${suite}/${NAME}_${STEPS}/seed0
  resume=(); ls -d $out/checkpoints/step_* >/dev/null 2>&1 && resume=(--resume latest)
  say "→ train $NAME on $suite ($STEPS steps) $FLAGS"
  if ! pixi run -e dev python scripts/train.py --config evolution/configs/smolvla_30k.yaml --repo_id lerobot/libero "${resume[@]}" \
      run.steps=$STEPS run.seed=0 run.ckpt_dir=$out run.keep_last=1 model.scheduler_decay_steps=$STEPS \
      dataset.episodes=$eps dataset.val_fraction=0.0 project.save_every=5000 project.run_name=${suite}-${NAME}-s0 \
      project.group=${suite}/${NAME} project.wandb_project=surgicalvla-evolution $FLAGS >> $LOG 2>&1; then
    say "⚠ train $suite failed"; continue
  fi
  ck=$out/checkpoints/step_$STEPS
  say "→ canonical eval $suite h$H seeds $SEEDS"
  if pixi run -e dev python scripts/benchmark.py eval --benchmark libero --checkpoint "$ck" --suites $suite --seeds $SEEDS \
      --out results/libero/canonical/evo/${NAME}_h$H -- --policy-arg "n_action_steps=$H" >> $LOG 2>&1; then
    say "✓ $suite: $(pixi run -e sim-eval python scripts/eval_libero_baseline.py aggregate --root results/libero/canonical/evo/${NAME}_h$H 2>/dev/null | grep $suite | head -1)"
  else
    say "⚠ eval $suite failed"
  fi
done
say "✓ promote $NAME done"
