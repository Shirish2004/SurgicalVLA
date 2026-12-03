# Progress (resume point)

Deadline: 2026-12-04 evening. User away; act without asking; rewrite paper/main.tex at the end.

## Done
- tools/gpu_governor.py (+ src/surgicalvla/governor.py), wired into trainer.fit and scripts/lerobot_eval.py (select_action wrapper, governor.json per eval).
- tools/storage_budget.py, tools/ckpt_gc.py, analysis/latest/manifest.json, protected.txt. GC applied (146.9 GB).
- Phase A failure profile, evolution/gap_map.md, cards H001-H004.

## Results so far
- H001 horizon 10: killed on seed 7002 (+4 < 5-point criterion); pooled +8 over seeds 7001/7002 noted as trend.
- H003: deferred on cost.

## Running (17:25)
- evolution/run_iter01_queue.sh (pid 1064385): H004 20 denoise steps at horizon 10, seed 7002 (compare with h10 = 84%).
- evolution/run_iter01b.sh (waits on 1064385): importance probe batch 4 -> tools/importance_report.py -> evolution/run_h002.sh (control vs top-4 VLM text layers unfrozen, 1000 steps, screen seed 7002 h50 vs baseline 80%).
- Never use pgrep -f on script names in wait loops: the wait loop matches itself. Wait on PIDs.

## Next
1. If H001 survives seed 7002: confirmed canonical eval of full_25k at the selected horizon (seeds 1000/2000/3000) and released SmolVLA at the same horizon.
2. H004 screen (20 denoise steps) on seed 7002 at selected horizon.
3. H002 importance probe and short unfreeze runs.
4. Rewrite paper with confirmed numbers.

## Notes
- Partial copy /media/protomate/Seagate/shirish/hf_cache (24 GB) left after aborted move; deletion was blocked, user to remove.
