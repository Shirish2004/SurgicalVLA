# Gap map

> **Archived (2026-12-14).** This records the LIBERO phase, which ended when the project moved to surgical benchmarks only. Its carry-overs (LoRA r32 recipe, 10 executed steps, fp32 master weights) are summarised in `docs/sota_plan.md` §1.1. New work is logged in `state/progress.md`.

Baseline: SurgicalVLA `full_25k` seed0 step 25000 (object tokens, auxiliary heads, explicit-to-latent CoT, routed expert; no planner, no orientation). 76.8% on LIBERO-Spatial, local simulator, 256 px, horizon 50, seeds 1000/2000 (1,000 episodes).

| # | Bottleneck (evidence) | Literature gap (cited) | What SurgicalVLA tries | How it fails (evidence) | Remedy candidates |
|---|---|---|---|---|---|
| G1 | Open-loop execution. At horizon 50 an episode gets about 6 replans; all 232 baseline failures are timeouts, and fresh-layout success rises from 76% (horizon 50) to 88% (horizon 10) on seed 7001. | Chunked policies trade reactivity for temporal consistency; ACT executes chunks with temporal ensembling [R18], SmolVLA uses asynchronous chunk execution [R1], and π0 executes partial chunks [R16]. The assumption "one 50-step chunk per observation is enough" is not tested on LIBERO in these papers. | The planner (v2) predicted motion inside the chunk to compensate. | The v2 planner became load-bearing and the matched result regressed (paper, Sec. VI). | H001 shorter execution horizon; H003 temporal ensembling of overlapping chunks. |
| G2 | Failures cluster by start location, not perception. Top drawer 46%, on ramekin 36%, next to plate 34%, on wooden cabinet 29% failure; detection rate 0.999 on failed episodes vs 1.000 on successes; gripper always actuates. | Assumption under test: "a 2D-pretrained VLM encodes the spatial relation and height of the start location" [R10, R11, R13]. | Object tokens give the instance position and depth. | Object tokens are used (zeroing costs 12.4 points) but the elevated and contained start locations still fail. | H002 Fisher-guided unfreezing of the VLM layers the action loss needs [R24, R26]; H005 per-suite longer SFT. |
| G3 | Frozen backbone with all adaptation in the expert. | Fine-tuning a VLM on action loss can degrade it [R19]; deeper layers are often redundant [R25]. Which layers the policy needs is an empirical question. | Backbone frozen, expert trained. | The re-trained SmolVLA control that also froze the backbone reaches 73.9% canonical; no evidence yet about unfreezing. | H002. |
| G4 | Ten Euler steps for flow sampling. | Flow matching quality depends on the number of integration steps [R39]. | Default 10 steps from SmolVLA [R1]. | Untested. | H004 more denoising steps (inference only). |

## Rows added 2026-12-04 (docs/vla_gap_report.md)

| # | Bottleneck (evidence) | Literature gap (cited) | What SurgicalVLA tries | How it fails (evidence) | Remedy candidates |
|---|---|---|---|---|---|
| G5 | No image augmentation in `trainer.py`; matched-horizon control beats the full model (86.9 vs 83.7), so added inputs are not the lever. | Augmentation is part of the LIBERO recipe of OpenVLA-OFT [R40]; assumption under test: "fixed-camera demonstrations need no augmentation". | Nothing. | Not tested. | H008. |
| G6 | Spatial tasks differ only by the instruction; failures cluster by start location. | LIBERO-Plus finds VLAs ignore language under perturbation [R22b]. | No language-dependent objective. | Not measured; language-ablation eval added. | H009. |
| G7 | No termination or has-next signal; planner sub-goal token fed back in the last segment. | High-level sub-task prediction in π0.5 [R23]. | v2 indicators (progress, completion) without halting. | Halting metrics not measurable before this iteration. | H010. |
| G8 | No orientation boundary; surgical handover needs bounded tool axis. | Continuous rotation representations [R41]; no VLA in [R10, R11] enforces orientation limits at decode time. | 6-D geodesic losses in auxiliary heads only. | Executed chunk unconstrained. | H011. |
| G9 | BF16 weights without FP32 master copy (precision audit). | Mixed-precision training keeps FP32 master weights (Micikevicius et al., arXiv:1710.03740). | — | H002/H005 void. | H007. |
