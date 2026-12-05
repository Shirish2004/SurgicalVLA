# Proposal: Self-Derived Reactive Skill Graph for SurgicalVLA

## 1. Related work surveyed (2026-12-05)

Verified on arXiv (title and authors checked, PDFs in `references/papers/`):

| Ref | Work | Core idea | Supervision | LIBERO evidence |
|---|---|---|---|---|
| R45 | Wake et al., arXiv:2501.03968 | GPT-4o writes a behaviour tree with free-text visual conditions; a second VLM call checks them on images | none (prompted GPT-4o) | none |
| R46 | Izzo et al., arXiv:2603.06084 | Small VLMs (incl. SmolVLM2-500M) fine-tuned to emit behaviour trees from an image and an instruction | GPT-5-mini teacher labels | none (BEHAVIOR-1K) |
| R47 | CycleVLA, arXiv:2601.02295 | Progress-aware VLA flags subtask transitions; VLM failure predictor triggers backtracking; MBR decoding over samples for retries | subtask progress labels + VLM | LIBERO, LIBERO-Plus (no numbers in abstract) |
| R48 | KEMO, arXiv:2606.23589 | Event-triggered keyframes (kinematics + visual filter) become memory tokens fused by gated cross-attention | none beyond demos | real robot only |
| R49 | Backtrack, arXiv:2610.32941 | Small failure head on frozen VLA features; on alarm, retrace recent motion and retry | rollout outcomes | LIBERO-Long up to +7.4 points (incl. SmolVLA) |
| R50 | Guided Action Flow, arXiv:2607.02092 | Action-value critic gradient steers flow sampling of a frozen VLA | rollout rewards | real robot only |
| R51 | Chavan et al., arXiv:2609.05369 | Task graphs + procedural memory + pseudo-gaze for VLA, incl. surgical-instrument handling | pseudo-gaze annotation | none |
| R52 | DiVeR, arXiv:2610.04933 | Verifier for best-of-N chunk selection, weighted toward decision-critical states | no step labels | LIBERO, RoboCasa |

Also relevant, not yet verified (search results only): See-Plan-Rewind (2603.09292), RePlan-VLA (2611.23843), ValueFormer (2608.02958), RePO-VLA (2605.09410), MG-Select (2510.05681), HiFOR (2610.40373), InSight (2606.24884). Forum and grant sources: ROBOTIS behaviour-tree VLA post; NAISS 2026/4-2134 (Lund, behaviour-tree guided VLA on LIBERO-Long).

## 2. Gap

Every structured long-horizon method above obtains at least one of its three ingredients from outside the policy:

1. Task structure (tree or graph): from an LLM/VLM prompt (R45, NAISS), a teacher model (R46), or human-authored graphs (R51).
2. Conditions and failure signals: from a separate VLM call (R45, R47, NAISS) or from rollout outcomes (R49, R50, R52).
3. Memory: recursive fusion (MemoryVLA) or fixed-schedule summaries; KEMO (R48) is event-driven but is not tied to a task structure.

Our own evidence adds a fourth point: memory timing is fragile. SurgicalVLA's planner memory, trained with a fixed 50-frame lag, collapsed to 54.7% at execution horizon 10 and recovered to 83.3% only after lag randomisation (H014). Schedule-based memory couples the policy to the execution horizon.

No surveyed work derives structure, conditions, memory and recovery all from the policy's own representations and the demonstrations' kinematics, without language segmentation, an external VLM, or teacher labels. That combination is what the label-free constraint of this project requires, and it is what a surgical deployment needs (no cloud model in the loop, auditable phases).

## 3. Proposed architecture

A reactive skill graph executed by SurgicalVLA itself:

- Nodes: manipulation phases discovered from the demonstrations by gripper events and end-effector speed minima (the keyframes `DemoTargets` already computes). No text per phase; each node is a learned phase embedding fed to the action expert in place of a sub-instruction.
- Conditions: heads on the pooled VLM prefix. Phase-done and has-next come from the termination head; a failure head (as in R49) is trained from the policy's own simulated rollouts (outcome only, no labels); the orientation boundary is a guard condition for surgical safety.
- Memory: event-keyed tokens. A keyframe token is written only when a phase-done condition fires, so memory content depends on task events, not on the execution horizon. This is the structural fix for the H014 failure, replacing lag randomisation.
- Recovery: when the failure head or a stalled progress estimate fires, retrace the recent executed motion back to the last phase keyframe (R49), then resample the chunk with consensus selection over N flow samples. The VLM prefix KV cache is reused, so N samples cost N action-expert passes and no extra backbone pass.
- Selection: verifier-free consensus (medoid of N denoised chunks) first; a learned verifier (R52) only if consensus fails. The reported reward hacking of best-of-N with imperfect verifiers (arXiv 2611.33398, unverified) applies to learned verifiers, so the consensus baseline comes first.

## 4. Claimed novelty

1. Fully self-derived structure: phases, conditions and memory events come from the demonstrations and the policy, with no LLM, VLM, teacher or language segmentation.
2. Event-keyed memory that is invariant to the execution horizon by construction, motivated by a measured failure mode (H014).
3. A single-model implementation: the graph's conditions read the same prefix the action expert uses, so the controller adds heads, not models, and stays within the latency budget of the asynchronous loop.

## 5. Screening plan (cheapest first, each with a kill criterion)

| Card | Change | Training | Benchmarks | Kill criterion |
|---|---|---|---|---|
| H015a | Consensus selection over N=4/8 flow samples with KV-cache reuse | none | Spatial screen, then Long | under +2 points on the screen |
| H015b | Failure head + retrace-and-retry | head only, from own rollouts | Long, Goal | under +3 points on Long |
| H015c | Event-keyed memory replacing the lagged planner memory | 3k-step continuation | Spatial at h10 and h50, Long | below s_mem at h10, or a gap of 3+ points between h10 and h50 |
| H015d | Full skill graph (phase nodes + conditions + recovery) | continuation | Long, Goal, LIBERO-Plus, handover | below the best of a-c |

H015b and H015d depend on the termination head; its single-factor screen (s_term) is running.

## 6. Revision (user constraint, 2026-12-05): in-model and benchmark-agnostic only

Every change must live inside the VLA and apply to any task of any benchmark. External task trees, VLM condition checkers and per-benchmark controllers are out. The plan becomes:

| Card | Change | Where it lives | Why it is general |
|---|---|---|---|
| H015a | Consensus decoding: N flow samples from one cached prefix, execute the medoid chunk | sampler | applies to every chunk of every task; no training |
| H015c | Event-keyed memory: a memory token is written when the model's own phase-done signal fires (gripper events and speed minima in training) | planner memory | removes the dependence on execution horizon for any task length |
| H016 | Self-derived recovery training: perturb demonstration states and supervise the action that returns to the demonstrated path | training data and loss | teaches recovery from the same demos, for every task, without recovery demos or labels |
| H017 | Progress head as an auxiliary objective, not as a controller | prefix heads | shapes the representation with task progress; useful for any task with a goal |
| H015b | Failure-triggered resampling: when the progress head stalls, resample with consensus instead of retracing | sampler | uses only model signals; no scripted motion |

Dropped: hand-built or VLM-built behaviour trees, VLM condition checks, retrace-to-keyframe motion scripts.
