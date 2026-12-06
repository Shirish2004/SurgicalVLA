# Progress (resume point)

Deadline: 2026-12-04 evening. User away; act without asking; rewrite paper/main.tex at the end.

## Done
- tools/gpu_governor.py (+ src/surgicalvla/governor.py), wired into trainer.fit and scripts/lerobot_eval.py (select_action wrapper, governor.json per eval).
- tools/storage_budget.py, tools/ckpt_gc.py, analysis/latest/manifest.json, protected.txt. GC applied (146.9 GB).
- Phase A failure profile, evolution/gap_map.md, cards H001-H004.

## Results so far
- H001 horizon 10: killed on seed 7002 (+4 < 5-point criterion); pooled +8 over seeds 7001/7002 noted as trend.
- H003: deferred on cost.

## Running (18:00)
- iter01b (pid 1173732): H002 control (expert-only, 1000 steps) then screen; then H002 unfreeze VLM text layers 0-3, then screen. Logs evolution/logs/h002_s0.log.
- iter03 (waits on H005 run_arm pid): H006 horizon retest seeds 7003-7005, then canonical confirm full_25k h50. GPU jobs strictly sequential (concurrent eval OOMed).
- iter04 (running, evolution/run_iter04.sh): canonical full_25k h10 seeds 1000/2000/3000 (83.4, 84.6, running), then smolvla_released h10 x3, full_25k h50 x3, H006 7003-7005. Then matched 2x2 table into paper via make_main_numbers.py.
- Paper rebuilt with screening table + importance figure (commit 50331b9); user pushes.

## Decision rules
- H002/H005 promote only if screen >= control + 5 points AND val fm_loss lower; then second seed (SCREEN_SEEDS=7001) before a longer run.
- Never use pgrep -f on script names in wait loops; wait on PIDs. YAML floats need a dot (1.0e-5).
## Notes
- Partial copy /media/protomate/Seagate/shirish/hf_cache (24 GB) left after aborted move; deletion was blocked, user to remove.

## 2026-12-04 01:30 IST
- PAPER.md (repo root) now governs paper writing. Paper rewritten to it (paper/CHANGELOG.md); backup of the previous text at paper/main_v1_backup.tex.
- Queue (one GPU job at a time): iter04 (full_25k h10 s3000, released h10 x3, full_25k h50 x3, H006) -> iter05 (smolvla_30k control h10 x3) -> iter06 (PCA features on GPU, then fig_pca with /usr/bin/python3).
- Any new python process on the NTFS/FUSE volume stalls for tens of minutes while an eval runs (page faults on HDD); do not run CPU jobs alongside evals.
- After the queue: python3 paper/make_main_numbers.py; /usr/bin/python3 paper/fig_pca.py; python3 tools/make_claims.py; latexmk in paper/ (outdir build_main); bash paper/check_submission.sh paper/build_main/main.pdf; review the outcome-dependent sentences (abstract, Against SmolVLA, What the policies represent), then commit.
- Precision audit: H002/H005 void (bf16, no fp32 master). Card H007 (fp32 master weights) pre-registered.
- Deadline: RSS Stage 1, 2026-12-04 AoE = 2026-12-05 17:30 IST.

## 2026-12-04 12:10 IST — new user task (architecture audit + SOTA push, all benchmarks)
- User: improve SurgicalVLA beyond SOTA on LIBERO (all suites), LIBERO-Plus, VLABench; architectural changes allowed; commit on this branch only; no permission asks; remove unneeded checkpoints; use Seagate; stream datasets.
- Done: docs/vla_gap_report.md (Phase 1), new modules (termination.py, boundary.py, training/augment.py), evaluation package src/surgicalvla/evaluation, scripts/publication_report.py, tools/profile_policy.py, tools/fit_orientation_cone.py, cards H008-H011, tests/test_v3_modules.py.
- Next GPU job after iter07: WAIT_PID=<iter07 pid> nohup evolution/run_iter08.sh (arms h007_fp32, h008_aug, h009_lang). Promote the best arm to a full 30k run from smolvla base with 3 canonical seeds.
- Python on this volume starts very slowly while an eval runs (minutes); run tests in background.

## 2026-12-06 08:50
- SurgicalVLA reverted to the full_25k design; reference r25c (full_25k + 3k FP32), 86.3% at h10 on seeds 7002-7004.
- Killed on SurgicalVLA: language FiLM, termination head, augmentation (continuation), consensus decoding, event memory; orientation boundary neutral (kept optional for safety).
- Killed on base: H008 augmentation (continuation), H009 language contrast. Kept: H007 FP32 trainable weights.
- Running: iter09 backbone arms from scratch (b500_16, b500_32, b2200_12), then iter10 (FiLM, LoRA).
- H016: frame capture + rollout exporter built; cache build and mixed loader pending (one to two GPU-days).
- Storage: / at 0.8% free and Volume at 7.3% free, both from data outside the project; user asked which folders may go.
