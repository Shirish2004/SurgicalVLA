# Evolution of SurgicalVLA

> **Archived (2026-12-14).** This records the LIBERO phase, which ended when the project moved to surgical benchmarks only. Its carry-overs (LoRA r32 recipe, 10 executed steps, fp32 master weights) are summarised in `docs/sota_plan.md` §1.1. New work is logged in `state/progress.md`.

Each entry follows gap → hypothesis → change → evidence → outcome. Numbers come from `evolution/ledger.jsonl`.

## Iteration 0: baseline

- Model: `full_25k` seed0 step 25000 (object tokens, auxiliary heads, explicit-to-latent reasoning, routed expert).
- Success: 76.8% on LIBERO-Spatial (local simulator, 256 px, horizon 50, 1,000 episodes).
- Profile: every failure is a timeout. Perception does not explain them (detection rate 0.999 on failed episodes, 1.000 on successful ones). Failures concentrate on four start locations: the top drawer (46 of 100 episodes fail), on the ramekin (36), next to the plate (34) and on the wooden cabinet (29).

## Iteration 1: screening

### H001 shorter execution horizon (gap G1)
- Change: execute 10 of 50 predicted actions before replanning.
- Evidence: seed 7001 +12 points (88% vs 76%); replication seed 7002 +4 points (84% vs 80%).
- Outcome: killed by the pre-registered 5-point criterion on the replication seed. The pooled +8 points stays a trend to retest with more episodes.

### H003 temporal ensembling (gap G1)
- Outcome: deferred; one policy call per step costs about 10x the evaluation time with live perception.

### H004 more flow-matching steps (gap G4)
- Change: 20 Euler steps instead of 10.
- Evidence: 85% vs 84% (seed 7002, horizon 10).
- Outcome: killed; integration error is not the bottleneck.

## Iteration 2: adapting frozen weights

### H002 unfreeze the VLM decoder layers ranked highest by gradient importance (gaps G2, G3)
- Evidence for trying it: the importance probe ranks decoder layers 0-3 highest among decoder layers (Fig. importance).
- Change: 1,000-step continuation with decoder layers 0-3 trainable, against an expert-only continuation.
- Evidence: control 78%, unfreeze 74% on seed 7002 (baseline 80%); validation FM loss 0.1949 vs 0.1948.
- Outcome: killed. Gradient importance marks where the loss pulls, not where a short adaptation pays off.

### H005 unfreeze the SigLIP layers with the highest importance (gaps G2, G3)
- Change: SigLIP layers 3-6 trainable for 1,000 steps.
- Evidence: 75% vs control 78% (seed 7002); validation FM loss 0.1953 vs 0.1949.
- Outcome: killed. Neither decoder nor encoder adaptation helps at this budget, so the remaining lever is execution (G1).
