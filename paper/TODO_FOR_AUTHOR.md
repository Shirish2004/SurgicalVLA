# TODO for the author (main.tex, RSS 2027 Stage 1)

Every `\pending{}` marker in main.tex prints in red and makes `check_submission.sh` fail on purpose.

## Results that the queue fills (scripts/run_stage1_evals.sh, log results/plan/stage1_evals.log)
- [ ] Matched 8k: `smolvla` arm vs `full` arm (results/ablations/libero_spatial/{smolvla,full}/seed0)
- [ ] Matched 25k: `smolvla_25k` vs `full_25k` (results/libero/canonical/{smolvla_25k,full})
- [ ] Arms: anticipate, subgoal, orient_both (done: 39.5%, CI [36.5, 42.5]), full_dense_param_matched
- [ ] Probes on full_25k: obj_zero, obj_shuffle (results/libero/canonical/probes/)
- [ ] Reference row: released smolvla_libero, 3 seeds (results/libero/canonical/smolvla)

## Not queued yet (needed for H3/H4 on the canonical stack)
- [ ] latent_drop and moe_random probes on full_25k (on the local stack they were +0.9 and +0.9 points, n.s.; these numbers are local stack only, so they cannot go in the paper as protocol numbers)
- [ ] Latency/VRAM per module, measured alone on the GPU after the queue (docs/architecture.md has batch-2 smoke numbers: 242 ms chunk + 236 ms perception; re-measure at batch 1)
- [ ] Failure categorisation: watch ~20 failed and ~10 successful rollouts per compared model (videos under results/.../videos)

## Decisions for you
- [ ] Method name: `\method` = SurgicalVLA. If a public repo or model card uses this name, it can break anonymity. Rename it or check.
- [ ] Title and abstract framing once the matched numbers are in (see the note in my report about canonical vs local stack).
- [ ] Keep or drop the v2 arms (anticipation, sub-goal, orientation) from the paper. main.tex currently describes v1 and mentions none of them. paper.tex (the earlier "Gnomon" pre-registration draft) covers v2.
- [ ] The surgical motivation is a framing only: no surgical data is evaluated. The intro says so explicitly; keep it that way.

## Facts in main.tex taken from repo docs (verify before submitting)
- "reproduces the released base model's actions at initialisation (relative error < 2e-3)": docs/architecture.md
- "442 M trained of 792 M parameters": docs/architecture.md (cost section)
- "~450 M-parameter" SmolVLA: SmolVLA paper
- Licences of SAM 3 / DINOv2 / Depth Anything V2 Small / TAPNext permit commercial use: project decision 2026-11-23. Check the licence of the exact checkpoints used.

## Build
`cd paper && latexmk -pdf -outdir=build_main main.tex` (system TeX Live; no pixi LaTeX environment yet), then `bash check_submission.sh build_main/main.pdf`.
