# TODO for the author (main.tex, RSS 2027 Stage 1)

## Pipeline to results
1. Remote A100: commands in docs/remote_30k.md (full model with every head/input + matched SmolVLA, 30k steps each).
2. Download both checkpoints (step 11 there), then locally:
   `nohup bash scripts/run_eval_30k.sh > results/plan/eval_30k.log 2>&1 &`
   This evaluates both 30k models, the third seed of the released SmolVLA, and five probes, then regenerates main_numbers.tex.
3. After that I write the results prose, the per-task figure (all ten tasks, sorted by gain over the matched baseline), the cost table and the failure analysis. Results prose is written only from the numbers, so it cannot presuppose a direction.

Approximate local eval time: full model ~1 h per seed, SmolVLA ~20 min per seed, probes ~1 h per seed each. That is about 20 h for everything at 3 seeds. If time runs short, the probes drop to 2 seeds.

## Decisions for you
- [ ] Method name `\method` = SurgicalVLA. With the general framing, a neutral name fits better, and a name matching a public repo can break anonymity.
- [ ] The 8k arms (anticipate, subgoal, orient_both, dense param-matched) are not in main.tex. They are not matched to the 30k models. They could support H4/H5 in one sentence if their evals are run.
- [ ] Questions only you can answer, for the intro and impact (I won't invent these): why small VLAs matter to your group (hardware, deployment target?), and which real robot or objects the planned experiments will use.

## Facts in main.tex taken from repo docs or code (verified against code 2026-11-30)
- Flow time: 0.999·Beta(1.5,1)+0.001 (modeling_smolvla_moe.py:624)
- Orientation confidence w = e²·min(1, |M|/200)·s (perception/orientation.py:57)
- Context tokens: 4 anticipation + 1 keyframe + 1 orientation (planner.py feedback; orientation token from orient_conditioning=both)
- FiLM zero-initialised on every expert layer's input norm (planner.py ExpertFiLM)
- Loss weights from the full_25k config.json; check them again against full_30k's config.json once it is downloaded
- The gated adapter h' = h + tanh(α)·CrossAttn(h, z) from the addendum is not implemented, so it is not in the paper

## Build
`cd paper && python3 make_main_numbers.py && latexmk -pdf -outdir=build_main main.tex`, then `bash check_submission.sh build_main/main.pdf`.
