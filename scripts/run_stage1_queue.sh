#!/usr/bin/env bash
# Stage-1 GPU queue: waits for the canonical evaluations, then the horizon sweep on fresh layouts,
# then the preliminary v2 arms (one training seed, canonical evaluation, 3 eval seeds).
#   nohup bash scripts/run_stage1_queue.sh > results/plan/stage1_queue.log 2>&1 &
# Arms that cannot finish before DEADLINE (epoch seconds) are skipped and reported as planned.
set -u
cd "$(dirname "$0")/.."
WAIT_PIDS=${WAIT_PIDS:-}
FULL=${FULL:-outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000}
ARMS=${ARMS:-"full anticipate subgoal orient_both full_dense_param_matched"}
STEPS=${STEPS:-8000}
ARM_HOURS=${ARM_HOURS:-5}
DEADLINE=${DEADLINE:-$(date -d "2026-12-03 12:00" +%s)}
N=~/.local/bin/notify
note() { echo "== $(date '+%F %T') $1"; [ -x "$N" ] && "$N" "$1" || true; }

HOLD=results/plan/HOLD_STAGE1
[ -e "$HOLD" ] && note "⏸ stage-1 queue held until $HOLD is removed"
while [ -e "$HOLD" ]; do sleep 60; done
for pid in $WAIT_PIDS; do
    while kill -0 "$pid" 2>/dev/null; do sleep 60; done
done

if [ ! -s results/horizon_sweep/full/selection.json ]; then
    note "🚀 horizon sweep (fresh layouts)"
    if pixi run -e sim-eval python scripts/horizon_sweep.py run --policy "$FULL" --name full; then
        note "✅ horizon sweep: $(tr -d '\n ' < results/horizon_sweep/full/selection.json | cut -c1-200)"
    else
        note "❌ horizon sweep failed"
    fi
fi

for arm in $ARMS; do
    left=$(( DEADLINE - $(date +%s) ))
    if [ "$left" -lt $(( ARM_HOURS * 3600 )) ]; then
        note "⏭ $arm not started: ${left}s left before the freeze (planned, not run)"
        continue
    fi
    note "🚀 arm $arm ($STEPS steps)"
    t0=$SECONDS
    if pixi run -e dev python scripts/benchmark.py ablate --suite libero_spatial --arms "$arm" --seeds 0 --steps "$STEPS"; then
        note "✅ arm $arm in $(( (SECONDS - t0) / 60 )) min"
    else
        note "❌ arm $arm failed"
    fi
done
note "🏁 stage-1 queue finished"
