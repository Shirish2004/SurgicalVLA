# Results analysis: predicted vs observed effect of each component

Predictions were written **before any arm was trained** (2026-11-24), so they can be checked
against the observations without hindsight. "Observed" is filled in from `results/results.json`
(`pixi run -e dev figures`) and the paired comparisons (`scripts/compare_arms.py`); every
observation cites its CI and the arm it is compared with. Negative and null results stay in.

Protocol: `configs/ablations/arms.yaml` (one suite, its demonstrations, 8k steps, batch
16 × 2 accumulation = 32, 3 training seeds × 3 evaluation seeds × 10 tasks × 50 starting states).

## Mechanistic constraints that shape the predictions

1. **The VLM is frozen** (`train_expert_only`, `freeze_vision_encoder`): 442 M of 792 M
   parameters train, all in the action expert, the heads, the object projector, the state
   projection and the latent queries. Losses read from the pooled VLM prefix could only reach
   those prefix inputs (about 10 M parameters), never the visual features. The auxiliary heads
   therefore read the action expert (`aux_source: expert`).
2. **Object tokens come from single frames**, with no memory. LIBERO-Spatial scenes hold two
   identical black bowls, so the policy receives up to 3 candidates and must use the
   instruction's spatial relation to pick one.
3. **The protocol baseline is 66 %** on Spatial (50-step open-loop horizon), not 90 %. There
   is room above the baseline, and the main failure mode of open-loop execution (drift within
   a chunk) is not what object tokens or reasoning address directly.
4. **Explicit CoT traces were negative before training**: every candidate trace raised
   `smolvla_libero`'s flow-matching loss (−0.01 to −0.35 gain, 19 segments; with the v3 cache,
   −0.0004 to −0.09 on 2 episodes). The traces are bootstrapped: round 1 is unfiltered.
5. **The explicit CoT head starts from scratch in effect**: it reads layer 16 of a 32-layer
   VLM through a copy of the final LM head, and its initial loss is about 22 nats (above
   uniform over the vocabulary, about 10.8).

## Predictions (LIBERO-Spatial ladder)

| Comparison | Factor | Predicted effect | Why | Observed |
|---|---|---|---|---|
| `oracle_vision` − `smolvla` | perfect object inputs + targets | **+5 to +15 pts** | upper bound; if ≤ 0, drop the vision components (gate) | – |
| `aux_only` − `smolvla` | auxiliary targets only | **0 to +3 pts** (likely within CI) | targets shape the expert, but the frozen VLM features cannot change; weights are small (0.02–0.1) | – |
| `objtok_only` − `smolvla` | object tokens as input | **+2 to +8 pts** | explicit target location and depth; ambiguity between identical bowls limits it | – |
| `objtok_only` − `frozen_control` | object structure vs more features | **> 0** if objects matter | same encoders and token count; a null here means "more features", not "objects" | – |
| `vision` − `objtok_only` | aux on top of tokens | **0 to +2 pts** | as `aux_only` | – |
| `cot_explicit` − `vision` | explicit text | **−3 to +2 pts** | bootstrap traces are noisy; the CoT head is weak at start; decoding adds latency | – |
| `cot_latent` − `vision` | future-latent tokens | **0 to +3 pts** | cheap, no decoding; predicts motion of the scene | – |
| `cot_curriculum` − `vision` | explicit → latent | **≥ `cot_latent`** | explicit supervision early, latent-only at inference | – |
| `full` − `cot_curriculum` | up-cycled MoE (3× FFN compute) | **0 to +3 pts** | more capacity; untested routing | – |
| `full_moe_matched` − `full` | compute-matched MoE | **−2 to 0 pts** | same FLOPs as dense; 2× inference latency from the dispatch loop | – |
| `vision_lora` − `vision` | LoRA r16 on the VLM decoder | **+2 to +8 pts** | the released 90 % checkpoint adapted its VLM; LoRA lets every loss shape the prefix | – |
| `vision_lora_vis` − `vision_lora` | + LoRA on SigLIP | **0 to +4 pts** | rendering domain gap (colours) is visual; costs 2× step time | – |
| `full_lora` − `full` | LoRA on the final model | **as `vision_lora` − `vision`** | | – |

Per-suite predictions for `full` − `smolvla`: largest on **Long** (multi-step tasks, where
phases and reasoning matter) and **Spatial** (target identification); smallest on **Object**
(single salient object; baseline already high).

## v2 predictions (written 2026-11-29, before any v2 arm was trained)

Same protocol as above (LIBERO-Spatial, 8k steps from `lerobot/smolvla_base`, batch 16 × 2,
canonical Docker image, eval seeds 1000/2000/3000 × 10 tasks × 50 init states). Stage-1
preliminary runs use one training seed and are labelled preliminary. Every effect is the
paired difference to `compare_to` with a cluster-bootstrap CI and McNemar's p.

Facts these rest on (`docs/anticipatory_arch_plan.md` §1): all 232 failures of the 25k full
model are 280-step timeouts with the target detected (control stalls, not perception misses);
62.5 % of them fall on 4 tasks; latent CoT and routing carry no measurable test-time effect;
LIBERO-Spatial bowls are rotationally symmetric.

| ID | Comparison | Predicted effect | Falsified if | Two candidate explanations of a null, and the experiment that separates them |
|---|---|---|---|---|
| H1a | `anticipate` − `full` | **+2 to +8 pts**, all of it from fewer timeouts; timeout share of failures stays ≈ 100 % | CI upper bound < +1 pt, or gain not on the stall-heavy tasks (4, 5, 8, 9) | (i) predictions unused: `planner_ablation=zero/shuffle` changes success by < 1 pt → usage problem; (ii) predictions used but wrong: high `antic_*` validation loss and high test-time consistency error → estimation problem; `anticipation_stopgrad` arm separates shortcut learning from useful conditioning |
| H1b | `indicators` − `full` | **0 to +2 pts** (training signal only) | — (diagnostic arm) | stall detector quality is measured offline: AUROC of `stall` against timeouts on the eval episodes |
| H2 | `subgoal` − `full` on Spatial; same on LIBERO-10 | Spatial **0 to +4 pts**; LIBERO-10 **+3 to +10 pts**, larger than on Spatial | LIBERO-10 effect ≤ Spatial effect | (i) keyframes are poor sub-goals: phase-classification accuracy of the planner vs speed-minimum confidence; (ii) the expert ignores the tokens: `planner_ablation` probe |
| H3a | `orient_both` − `full` on Spatial | **−1 to +1 pt** (bowls are symmetric; eef orientation varies little in Spatial) | effect < −2 pts (regression) | (i) symmetric objects give near-zero object-orientation confidence (estimator validation); (ii) FiLM destabilises training: `orient_tokens` vs `orient_film` |
| H3b | `orient_axis` − `orient_both` on the controlled yaw task | gain grows with the yaw range; ≈ 0 for yaw ⊂ [−15°, 15°]; **+10 to +30 pts** for the held-out bins | no growth with yaw range | (i) estimator noise: `oracle_orientation` closes the gap → noise; (ii) insufficient expressivity: oracle also fails → capacity/conditioning; parameter-matched control rules out size |
| H4 | `objtok_only` − `frozen_control` (existing), plus slot-shuffle probe | object content > grid (> 0), shuffle ≈ 0 (already observed at test time: −1.2 pts, n.s.) | grid ≥ objects | (i) the policy uses geometry (box, depth): zero the DINOv2 feature at test time; (ii) uses appearance: zero the pose vector |
| H5 | `full` − `full_dense_param_matched`; `moe_symmetry_broken` − `full` | `full` − dense-param-matched **−2 to +2 pts** (capacity, not specialisation); symmetry breaking raises routing entropy spread across tasks but **0 to +2 pts** | `full` beats the dense control by > 3 pts *and* random routing hurts | (i) experts identical (entropy 0.999, random routing = no effect): symmetry-broken arm tests this; (ii) router input carries no task signal: per-task expert share spread with symmetry breaking |
| — | `full_v2` − `full` | **+3 to +10 pts** | CI upper bound < +2 pts | leave-one-out arms `full_v2_no_*` attribute the effect |

Cost predictions (measured where marked): the planner adds 8.4 M parameters and 1.0 GFLOP per
sample (measured, `results/smoke/v2_modules.json`), FiLM 5.9 M; per-chunk latency +5 to +15 ms;
the orientation descriptor ≈ 1 ms per candidate on the CPU.

## Observed

Not yet run. This section is filled in per suite as arms finish, with:
- the paired difference and its 95 % cluster-bootstrap CI;
- McNemar's p;
- the per-task breakdown;
- the object-token usage probe (`object_token_ablation` zero / shuffle);
- the CoT action-likelihood gain per phase (`val/cot_gain/*`);
- the per-loss gradient cosines (`grad/cos/*`).
