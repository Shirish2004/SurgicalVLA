# Architectural gap report (Phase 1, 2026-12-04)

Scope: the SurgicalVLA policy (`src/surgicalvla/modules/modeling_smolvla_moe.py`, `planner.py`, `orientation.py`, `object_encoder.py`, `moe_layers.py`), the training loop (`src/surgicalvla/training/trainer.py`, `scripts/train.py`), the demo-derived targets (`src/surgicalvla/pseudolabels/demo_targets.py`) and the evaluation path (`scripts/benchmark.py`, `scripts/lerobot_eval.py`, `scripts/eval_libero_baseline.py`, `src/surgicalvla/utils/eval_instrument.py`).

Measured state at the time of writing (canonical LeRobot simulator, LIBERO-Spatial, 3 seeds x 500 episodes, horizon 10):
re-trained SmolVLA control (`smolvla_30k`) 86.9% [84.7, 88.9]; released `lerobot/smolvla_libero` 85.1% [82.8, 87.5]; SurgicalVLA `full_25k` 83.7% [81.3, 86.0]. At matched horizon the added modules do not yet beat the plain control (paired difference -3.1 points, p = 0.011). The goal of >95% requires roughly a 3x reduction in the failure rate of the best configuration.

Each section states what the code does, the gap, the change made in this iteration (all behind flags, off by default), and how it is measured.

## 1. Action representation and SE(3) orientation

**Current.** Continuous flow matching over 50-step chunks of 7-D end-effector deltas (3 translation, 3 axis-angle rotation, 1 gripper) [R1, R39]; no discretisation, so no binning jitter. Rotation targets in the auxiliary heads already use the continuous 6-D representation with a geodesic loss (`orientation.py: geodesic_loss_6d`) [R41]. The proprio state carries the end-effector orientation as axis-angle; `OrientationContext` converts it to 6-D before use. The flow-matching loss on rotation dims is plain MSE in normalised axis-angle delta space (`fm_rot_weight` scales it).

**Gap.** (a) The per-step rotation delta stays axis-angle. For LIBERO's OSC controller the deltas are small (|ω| well below π), so the discontinuity of axis-angle at π does not arise in the action space; changing the action parameterisation would break compatibility with every released LIBERO checkpoint and gives no expected gain on these benchmarks. Kept as is, documented. (b) No orientation boundary: nothing prevents a predicted chunk from rotating the tool axis outside the range seen in demonstrations, which is the safety property a surgical handover needs. (c) No test-time constraint on the executed chunk.

**Change.** `modules/boundary.py: OrientationBoundary` (`orient_boundary`, `orient_boundary_project`). It fits, label-free from the demonstrations, the mean tool axis (z column of the end-effector rotation), a cone = quantile of the axis deviation + margin, and per-dim action bounds. Training adds a differentiable penalty on the denoised chunk estimate `â = x_t − t·v_θ` (weighted by `(1−t)²`): a box hinge on rotation deltas and a cone hinge on the integrated orientation `R_{k+1} = exp(s·ω_k) R_k` (s = controller rotation scale, 0.5 rad for LIBERO OSC). Inference optionally projects each chunk into the box and cone by step-wise shrinking of the offending rotation delta.

**Measured by.** OBVR (step and episode rate), max violation (deg), tool-axis max deviation, geodesic rotation path (`evaluation/trajectory.py`), with the cone from `tools/fit_orientation_cone.py` so models without the module are scored on the same cone.

## 2. Vision-action collapse and language grounding

**Current.** Two cameras (agent view + wrist) and the 8-D proprio state enter the VLM prefix (SmolVLA design); the expert reads the prefix through interleaved cross-attention. Optional object tokens from frozen perception. No image augmentation in training (`trainer.py` applies none). No objective requires the action to depend on the instruction.

**Gap.** LIBERO-Plus [R22b] shows that current VLAs are most fragile to camera and robot-initial-state changes and often ignore language. In LIBERO-Spatial the ten tasks share objects and differ only in which bowl the instruction names, so a policy that keys on layout rather than language succeeds on fixed initial states and fails when the layout is perturbed. Without augmentation the policy can also overfit to exact pixel positions; OpenVLA-OFT reports image augmentation as part of its LIBERO recipe [R40].

**Change.** (a) `training/augment.py: BatchImageAugment` (`run.image_aug`): per-sample random-resized crop and small rotation via one affine grid, brightness/contrast/saturation/hue jitter, on GPU, training only. (b) Language counterfactual hinge (`lang_contrast_weight`): the same noisy chunk is denoised with the instruction of another batch row; the loss requires the flow error under the wrong instruction to exceed the error under the right one by a margin, only on rows whose instructions differ. This is self-supervised (instruction strings come with the demonstrations). (c) Language FiLM (`lang_film`): the pooled VLM output over the instruction tokens modulates the input norm of every expert layer (zero-initialised, so training starts at the unmodified policy), the conditioning OpenVLA-OFT adds for language grounding [R40]. (d) Evaluation-time instruction perturbation (`SVLA_LANG_MODE=blank|swap`) for language-ablation and goal-swap sensitivity.

**Measured by.** LIBERO-Plus per-axis and per-level success and ΔSR against unperturbed LIBERO; language drop (normal − blank, normal − swap); `language_ignored` failures (success at the original goal under a swapped instruction).

## 3. Sub-goal anticipation, progress and termination

**Current.** The v2 planner (`planner.py: FuturePlanner`) predicts multi-horizon anticipation, the hindsight next keyframe and progress/completion indicators, and feeds them back as expert-side tokens; a stall monitor tracks progress at inference. All are off in the matched runs. There is no termination signal: the policy keeps emitting chunks until the environment stops it; the next-sub-goal token is fed back even in the last segment, where no next sub-goal exists.

**Gap.** No explicit done/hold behaviour and no conditioning of the anticipation on whether a further sub-goal exists (risk of hallucinated continuation after the last step).

**Change.** `modules/termination.py: TerminationHead` (`termination`): from the pooled prefix and state it predicts progress p_t ∈ [0, 1], done (last `termination_window` frames of a demonstration) and has-next (another keyframe follows the current sub-goal); all targets are derived from demonstration timing and the existing label-free keyframes (`demo.frames_left`, `demo.has_next`). With the planner on, the fed-back sub-goal token is gated by p(has-next) (`termination_gate_subgoal`), so anticipation is expressed only when a next step exists. `halt_on_done` replaces a chunk with a hold (zero raw delta, gripper held) after `halt_patience` consecutive chunks with p(done) above `halt_threshold`.

**Measured by.** Premature-halt rate, false-continuation rate (post-success chunks without a done signal), p(done) at success, has-next precision/recall/F1 (`evaluation/halting.py`). Terminal hold drift needs the simulator to keep stepping after success; the LeRobot loop freezes a finished environment, so it is reported as not measurable in this harness rather than estimated.

## 4. Chunking, temporal consistency and reactivity

**Current.** Chunk 50, execution horizon screened (H001/H006): horizon 10 adds +18.3 points over 50 for `full_25k` and +13.0 for the control; 20 denoising steps add nothing (H004). No temporal ensembling (H003 deferred). The state enters every replan.

**Gap.** Smoothness is not measured, so the reactivity/consistency trade-off is unquantified.

**Change.** Trajectory metrics recorded for every evaluation episode from the raw state (`evaluation/recorder.py`, on by default, `SVLA_EVAL_TRAJ=0` to disable): mean squared and dimensionless jerk, SPARC, path length and straightness, action jitter, tail motion (deadlock), time to completion, per-step policy latency (mean, p95, p99, control Hz).

## 5. Fine-tuning recipe and forgetting

**Current.** Frozen VLM, trained expert; BF16 weights with AdamW and no FP32 master copy (precision audit: at lr 2e-5 a step is below half a BF16 ulp for 94% of decoder layer 0-3 weights; at peak lr 8.9% of expert weights cannot move). H002/H005 unfreezing results were void for this reason. Per-suite training only; no co-training.

**Gap.** Optimisation precision silently limits every fine-tune, and late in the cosine schedule the expert stops learning.

**Change.** `run.fp32_trainable`: trainable parameters are kept in FP32 (autocast BF16 compute); checkpoints load into the BF16 inference model unchanged. This is the cheapest candidate with a known mechanism and is screened first (card H007).

## 6. Backbone (unrestricted since 2026-12-04)

**Current.** SmolVLM2-500M, first 16 of 32 decoder layers, frozen; SigLIP frozen.

**Change.** Matched from-scratch probes (H012, H013): all 32 layers; SmolVLM2-2.2B (Apache-2.0) at half depth; LoRA r32 on decoder and SigLIP with FP32 adapters; full VLM fine-tuning as an optional arm. Same recipe (FP32 master weights, augmentation), same steps and screen seeds; cost reported with `tools/profile_policy.py`.

## Evaluation suite (Phase 3)

`scripts/publication_report.py` aggregates any set of evaluation directories into JSON, CSV and LaTeX: per-suite SR with seed mean ± std and t-interval, Wilson interval over episodes and task-cluster bootstrap; per-task SR; LIBERO average over suites; LIBERO-Plus axis × level table with ΔSR against a reference run (axis from the upstream classification file when given, keyword match otherwise); VLABench per-track SR and any intention/progress scores the simulator reports (track mapping from a file); language ablation table; trajectory, safety, halting and latency columns; failure taxonomy counts (`evaluation/taxonomy.py`: perception/grounding, language ignored, orientation violation, grasp slip/precision miss, premature halt, false continuation, kinematic deadlock, timeout).

Limits stated up front: translational/rotational error at keyframes needs the target pose, which only simulator state provides; per the label-free rule it is a validation metric and needs a simulator-state hook not present in the canonical container. Parameter count, GFLOPs and peak VRAM come from `tools/profile_policy.py`.

## Order of screening

Following CLAUDE.md (training signal before adapters before module swaps): H007 FP32 master weights, H008 image augmentation, H009 language counterfactual, then H010 termination (neutral for LIBERO success, needed for halting metrics) and H011 orientation boundary (safety metrics; success must not drop).
