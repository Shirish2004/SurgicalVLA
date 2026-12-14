#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/kvla/queue.log
mkdir -p outputs/kvla
note() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; command -v notify >/dev/null && notify "$*" || true; }
watch() {
  local run=$1 level=$2 task=$3
  mkdir -p "$run"
  nohup pixi run -e dev python scripts/kvla_rollout_watch.py --run "$run" --level "$level" --tasks "$task" \
    --every 500 --until 12000 >>outputs/kvla/rollouts.log 2>&1 &
  note "→ rollout watcher $run ($task, every 500 steps)"
}
run() {
  local cfg=$1; shift
  note "→ start $cfg $*"
  if pixi run -e dev python scripts/train_kvla.py --config "$cfg" "$@" >>"$LOG" 2>&1; then
    note "✓ done $cfg $*"
  else
    note "⚠ failed $cfg $* (see $LOG)"
  fi
}
if [ -n "${WAIT_PID:-}" ]; then
  note "→ waiting for training pid $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
K=outputs/kvla
watch $K/surgvla_level_21/seed0_fullvlm/policy level_21 T2-1
run configs/kvla/surgvla_level_21.yaml --stage policy run.save_every=500 run.name=kvla-surgvla-l21-fullvlm \
  run.out=$K/surgvla_level_21/seed0_fullvlm $(cat configs/kvla/full_vlm.overrides)
watch $K/surgvla_level_1/seed0/policy level_1 T1-1
run configs/kvla/surgvla_level_1.yaml --stage policy run.save_every=500
watch $K/surgvla_level_3/seed0/policy level_3 T3-1
run configs/kvla/surgvla_level_3.yaml --stage policy run.save_every=500
