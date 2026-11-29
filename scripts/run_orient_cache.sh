#!/usr/bin/env bash
# Orientation cache for one LIBERO suite (two GPU workers), completeness check, Hub push, then the Stage-1 queue.
#   nohup bash scripts/run_orient_cache.sh > results/plan/orient_cache.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
SUITE=${SUITE:-libero_spatial}
BASE=${BASE:-v3-dfd05ccb2f89}
WORKERS=${WORKERS:-2}
CACHE_REPO=${CACHE_REPO:-Shirish24/surgical-vla-cache}
EPISODES=configs/data/libero_${SUITE}_episodes.json
N=~/.local/bin/notify
note() { echo "== $(date '+%F %T') $1"; [ -x "$N" ] && "$N" "$1" || true; }

note "🚀 orientation cache: $SUITE, $WORKERS workers"
t0=$SECONDS
pids=()
for i in $(seq 0 $((WORKERS - 1))); do
    while [ "$i" -gt 0 ] && [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt "${MIN_FREE_MB:-6000}" ]; do
        sleep 60
    done
    pixi run -e dev python scripts/make_orientation_cache.py --repo-id lerobot/libero --root data/libero --out pseudolabels \
        --base-cache "$BASE" --episodes "$EPISODES" --shard "$i/$WORKERS" > "results/plan/orient_cache_w$i.log" 2>&1 &
    pids+=($!)
    sleep 60
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done

read -r have want name < <(pixi run -e dev python - "$EPISODES" <<'PY'
import json, sys
from pathlib import Path
want = set(json.load(open(sys.argv[1])))
m = sorted(Path("pseudolabels/lerobot__libero").glob("orient-v*/manifest.json"), key=lambda p: p.stat().st_mtime)[-1]
have = {int(e) for e in json.loads(m.read_text())["episodes"]}
print(len(want & have), len(want), m.parent.name)
PY
)
if [ "$rc" -ne 0 ] || [ "$have" != "$want" ]; then
    note "❌ orientation cache incomplete: $have/$want episodes ($name) after $(( (SECONDS - t0) / 60 )) min; re-run to resume"
    exit 1
fi
note "✅ orientation cache $name: $have/$want episodes in $(( (SECONDS - t0) / 60 )) min"

if pixi run -e dev hf upload-large-folder "$CACHE_REPO" pseudolabels --repo-type dataset --private \
    --include "lerobot__libero/$name/**" --exclude "*.lock" --exclude "*.tmp" --num-workers 8; then
    note "✅ pushed lerobot__libero/$name to $CACHE_REPO"
else
    note "❌ Hub push of $name failed"
fi

if [ -n "${THEN_QUEUE:-1}" ] && ! pgrep -f run_stage1_queue.sh >/dev/null; then
    WAIT_PIDS="$(pgrep -f run_p0_canonical.sh | tr '\n' ' ')" nohup bash scripts/run_stage1_queue.sh >> results/plan/stage1_queue.log 2>&1 &
    note "▶ stage-1 queue restarted"
fi
