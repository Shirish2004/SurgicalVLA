# Progress (resume point)

Deadline: 2026-12-04 evening. User away; act without asking; rewrite paper/main.tex at the end.

## Done
- tools/gpu_governor.py (+ src/surgicalvla/governor.py), wired into trainer.fit and scripts/lerobot_eval.py (select_action wrapper, governor.json per eval).
- tools/storage_budget.py, tools/ckpt_gc.py, analysis/latest/manifest.json, protected.txt. GC applied (146.9 GB).
- Phase A failure profile, evolution/gap_map.md, cards H001-H004.

## Running
- evolution/run_iter01_screen.sh: H001 horizon 10 vs 50 on fresh layouts, seed 7002 (sim-eval env; dev env lacks libero).

## Next
1. If H001 survives seed 7002: confirmed canonical eval of full_25k at the selected horizon (seeds 1000/2000/3000) and released SmolVLA at the same horizon.
2. H004 screen (20 denoise steps) on seed 7002 at selected horizon.
3. H002 importance probe and short unfreeze runs.
4. Rewrite paper with confirmed numbers.

## Notes
- Partial copy /media/protomate/Seagate/shirish/hf_cache (24 GB) left after aborted move; deletion was blocked, user to remove.
