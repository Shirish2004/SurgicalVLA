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

## 2026-12-14 — SOTA plan written (generalist; superseded by the surgical pivot below)
- docs/sota_plan.md: verdict, caveats C1-C13 with fixes, closed components, target architecture v4
  (relation-invariant object tokens, grasp-derived target scorer, stop-grad skill head with boundary
  replanning + adaptive horizon, target-conditioned flow matching, SE(3) action chunks, gripper
  hysteresis, state dropout), ablation matrix A0-A8, per-benchmark plans (LIBERO, LIBERO-Plus,
  VLABench, surgical handover), dataset table, 4-phase run order with GPU-day budget and gates.
- Current measured picture in the plan: a_lora32s 87.3/84.3 (6k LoRA, 2 seeds), smolvla_30k 86.9
  (h10, 3 seeds), r25c 86.3 (screen), r25l 85.3 (screen), b2200_12m 80.7/86.7. No SOTA claim is
  defensible: harness does not reproduce the reported SmolVLA average (64.5 h50 local vs ~87.3).
- No new training or evaluation was run for this document.

## 2026-12-14 — pivot to surgical benchmarks (plan rewritten)
- `docs/sota_plan.md` rewritten around surgical benchmarks. Primary: **SurgVLA-Bench**
  (SurRoL/PyBullet, 8 tasks, 800+ demos, arXiv 2606.29247, MICCAI 2026). Secondary: **SurgicAI**
  (AMBF/ROS, explicit handoff). Stretch: ORBIT-Surgical. SutureBot/Open-H offline only.
- Published scores to beat (reported, not reproduced): best single-model average **24.5**
  (OpenVLA); best per-level **38.0 / 27.3 / 29.0**; hard cells T1-2 needle **8**, T2-2 needle with
  distractors **10**, T3-2 hemostasis **2**. SmolVLA row 0/8/0/0/0/10/0/0 = **2.25**; single-task
  T1-1 82% per the authors.
- Architecture retargeted: relation tokens + target scorer (T2), skill head + boundary replan +
  adaptive horizon (T3), target head + TCFM (T1-2/T2-3/T3-2), SE(3) + gripper head (T1-1/T1-2).
  Ablation matrix A0–A8 retargeted to surgical levels/tasks.
- Two tracks: `per_level` (matches published protocol; headline) and `all_tasks` (single model;
  compare only to our own baseline).
- Blocker: SurgVLA code and dataset declare **no licence**. Email authors for written permission;
  prepare MIT SurRoL regeneration fallback. Do not release weights until closed.
- No published SurgVLA row reproduced yet; harness not installed. Next: Phase 0 in
  `sota_plan.md` §10 — oracle ≥90% on all 8 tasks, dataset audit, 7-D→5-D adapter, SmolVLA per-level
  reproduction, then `gate_s0.md`.
- Harness staged at `/media/protomate/Seagate/shirish/surgical_bench/SurgVLA` (+ `SurRoL`), cloned
  shallow. The repo's README names `Open_requirements.txt`, which is **not in the repo**; dependency
  set must be inferred from `setup.py` + eval imports. No conda env created yet.
- Dataset audit (metadata + one shard per split, 80/90/90/75 MB): L1 simple; L2-1 simple L2;
  L2-2 is the **contrastive/detailed instruction** variant ("pick up the gauze , not the needle");
  L3 composite. Published L2 model uses `level_2_1` (`pi0_level_2_1` / `pi05_level_2_1` configs).
  Instruction strings recorded in `sota_plan.md` Appendix C.
- Exact 7-D→5-D adapter extracted from `surrol/tasks/task1_test_*_eval.py`: `delta_pos = [dx,dy,dz] /
  0.01 / SCALING`, normalise by max-abs if >1, `dyaw = dc` clipped ±0.4, gripper `grip-0.3` → ±0.5.
  Implemented in `src/surgicalvla/evaluation/surgvla.py` (task table, level map, adapter); 12 tests
  pass with `pixi run -e dev pytest -q tests/test_surgvla_adapter.py`.
- No new training or evaluation was run for this entry.

## 2026-12-14 — plan v3: model first (SurgicalVLA-K), simulator benchmarks second
- `docs/sota_plan.md` rewritten (v3): Part I model = SurgicalVLA-K (kinematic-prior flow matching:
  flow source centred on a min-jerk SE(3) path to the model's own label-free target, uncertainty-scaled;
  classical-vision tokens: mask moments/principal axis, tip polarity, specular mask, eef image point;
  relation tokens + grasp-event scorer; mode head with debounced replan; classical safety filter:
  limits, cone, RCM, CBF keep-out, release gate). Arms K0–K10, phases M0–M7.
- Part II benchmarks (simulator + data): SurgVLA-Bench primary (24.5 avg; 38.0/27.3/29.0; 8/10/2);
  HandoverSim (GenH2R ~86 s0, 41/68 t0/t1, verify); R2HandoverSim (IROS 2026, 5 metrics, copy Table I);
  SurgicAI conditional; ORBIT stretch; LIBERO family regression only.
- `docs/sat_bench_plan.md` v0.2: model-first gating, 20 GiB GPU, Arena vs ManiSkill3 in Gate B0,
  R2HandoverSim metric anchoring, MANO non-commercial caveat, new tasks H-08..10, M-07..10, T-07..10,
  X-04, ranking table, name-collision note (SAT).
- No training or evaluation run.
- User (2026-12-14): use SurgicalSAM (AAAI 2024, MIT code, unlicensed checkpoints, EndoVis classes,
  frozen SAM ViT-H + prototype class-prompt encoder) instead of SAM3. Folded into sota_plan §3.3,
  arm K11, caveat S19, action 7. New object prototypes from self-derived grasp/contact-event masks.
- Cleanup done (commits a37d8d7, f85089b). Pre-existing test failures, not from the cleanup:
  5 in test_smolvla_moe/test_v2_model (modeling_smolvla_moe.py:982 NoneType.shape) and
  test_resume::test_launcher_resume_flag (expects --resume with no checkpoint).
- SAT-Bench plan v0.3 (2026-12-14): built on the local stack — WardZero (/media/protomate/Volume/shirish/Phd/WardZero,
  v3.1, Apache-2.0: theatre, 7 instruments, surgeon mannequin, scrub-nurse oracle 19/20, 60 LeRobot demos, MuJoCo +
  Isaac from one layout), i4h-workflows v0.9 (~/i4h-workflows: Arena runtime, remote-policy protocol, GR00T
  policies for G1 tray/cart/trocar, SO-ARM scissors), mantf-g1-hospital (Isaac 6.2 people, contacts, close calls).
  Dual backend (MuJoCo sweeps, Isaac realism), G1 reference embodiment, Isaac pin 6.0.1 recommended (installed 6.2 rc).
- 2026-12-14: final SurgicalVLA-K architecture in docs/sota_plan.md §3.0/§3.11 (own VLA; KI flow expert + KPFM source,
  FAST aux tokens, advantage indicator + CFG, 201-bin value model, RECAP three-stage pipeline). ScrubBench decisions in
  docs/sat_bench_plan.md §14 (Isaac 6.2, separate repo + submodules, Piper first, whole-body VLA, GR00T both ways).
  Built src/surgicalvla/kvla/ (se3, prior, flow, fast, value, backbone, expert, model, safety, labels, recap);
  tests/test_kvla.py 24 pass. Real SmolVLM2-500M backbone smoke (16 layers, frozen, bf16, 2×2 views 256px, H=50):
  3 train steps finite, 33.8M trainable, sample 10 steps 0.05 s, peak 1.34 GiB.
  Next: data adapter (LIBERO / SurgVLA state → eef pose, relative SE(3) action chunks, self targets/modes),
  training script with governor + W&B, K0 vs K1 short probes.
- 2026-12-14 17:55: SurgicalVLA-K training stack committed (7ff4e8c). VLM trains (LoRA r32 text+vision default,
  full mode with fp32 masters). Data: SurgVLA-Bench LeRobot export downloaded (1.3 GiB) to
  /media/protomate/Seagate/shirish/surgical_bench/hf_surgvla/lerobot/{level_1,level_21,level_22,level_3};
  labels in data_kvla/. LIBERO action units fitted: 0.01143 m/unit (R² 0.91), 0.0928 rad/unit, world-frame
  rotations (R² 0.61 vs body 0.26). Queue (scripts/run_kvla_queue.sh, log outputs/kvla/queue.log):
  SurgVLA level_21 policy SFT 12k steps seed0 → LIBERO-Spatial 30k steps seed0. W&B
  building-text/surgicalvla-k run i51gyw1s. 11.5 GB GPU, ~2.6 s/step (32 samples).
  SurgVLA eval env (SurRoL) still not installed: plan action 2.

## 2026-12-14 (evening): surgical-only scope
- User decision: LIBERO, LIBERO-Plus and VLABench dropped; surgical benchmarks only. Execution horizon 10 on every dataset.
- Training fixes: target-head σ floor 0.005 + β-NLL (gradient norm had reached 150–260), action-token loss weight 1.0, best checkpoint kept. Level 2-1 LoRA run resumed from step 1000 (W&B x0c2lvlu).
- SurRoL installed in the libero pixi env; `scripts/surrol_server.py` (EGL headless); missing Vein/Spleen meshes copied under the names the URDFs expect. Oracle direction check matches the model's first step.
- Rollout watcher (`scripts/kvla_rollout_watch.py`): every 500 steps, one trained task, 2 seeds, MP4 + success.csv under `<run>/policy/rollouts/`.
- Queue: L2-1 LoRA → L2-1 full VLM (matched) → L1 → L3, each with a watcher.
- Docs rewritten for the scope (README, NEXT, CLAUDE.md §1/§4/§6, architecture, evaluation, configs, limitations, sota_plan, kvla_training); 10 LIBERO-era docs removed; evolution records marked archived.
