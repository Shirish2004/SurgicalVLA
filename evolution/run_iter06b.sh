#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
LOG=evolution/logs/iter06.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; ~/.local/bin/notify "SurgicalVLA iter06: $*" >/dev/null 2>&1 || true; }
export CUDA_VISIBLE_DEVICES="" SVLA_GOVERNOR=0
for m in surgicalvla smolvla; do
  say "→ feature extraction $m on CPU, fixed probe frames"
  pixi run -e dev python tools/feature_pca.py --model $m --device cpu >> "$LOG" 2>&1 && say "✓ features $m" || { say "⚠ features $m failed"; exit 1; }
done
/usr/bin/python3 paper/fig_pca.py >> "$LOG" 2>&1 && say "✓ PCA figure and probe numbers" || say "⚠ fig_pca failed"
say "✓ iter06 done"
