# Evolution ledger

## iter00 — baseline and profiling (2026-12-03)
- Baseline: `full_25k` seed0 step 25000, 76.8% LIBERO-Spatial (local simulator, 256 px, horizon 50, seeds 1000/2000).
- Profiling: all 232 failures are timeouts; perception is not the bottleneck (detection 0.999 on failures); failures cluster on 4 start locations (gap map G2). Perception 243 ms and policy 258 ms per chunk per environment.
- Infrastructure: GPU governor in the training and evaluation loops, storage budget, checkpoint GC (146.9 GB reclaimed).
- Known constraint violation: `/` has 1.1% free; the HuggingFace cache (48 GB) cannot move to the exFAT Seagate volume, which has no symlink support.

## iter01 — screening (2026-12-03)
- H001 horizon 10: replication seed 7002 +4 points (84% vs 80%), below the 5-point kill criterion → killed. Pooled +8 points over two seeds, noted as a trend.
- H003 temporal ensembling: deferred on cost.
- Governor: first eval breached the 90% ceiling for 7 consecutive samples (perception bursts). Fix: throttle per perception frame and a forced 1.5 s pause after 2 consecutive breaches.
- H004 20 denoising steps: 85% vs 84% at horizon 10, seed 7002 → killed (+1 < 2 points).
- Governor after the perception fix: max streak 5 (was 7), still above 3. Added a throttle point per denoising step.
- H002 control (expert-only, 1000 more steps at lr 2e-5): 78% on seed 7002 (baseline 80%), val FM loss 0.1949. Continuation alone adds nothing.
- H002 unfreeze VLM decoder layers 0-3: 74% vs control 78%, val FM loss 0.1948 vs 0.1949 → killed.
- Governor in training after per-micro-batch throttle: max streak 3 (within limit).
- H005 first attempt OOM at batch 16 (SigLIP activations); rerun at batch 8 x accum 4 (same effective batch 32), concurrent with the canonical baseline confirm.
- Concurrent eval + training OOMed the eval (training held 10.5 GB). Rule: GPU jobs run strictly one at a time. iter02 stopped; iter03 queues H006 then the canonical confirm after H005.
- H005 unfreeze SigLIP layers 3-6: 75% vs control 78%, val FM loss 0.1953 vs 0.1949 → killed. Adapting frozen VLM weights for 1,000 steps does not help at this data scale.
- Canonical confirm full_25k h10, seed 1000: 83.4% (500 episodes); governor max streak 3.
- Canonical confirm full_25k h10, seed 2000: 84.6% (500 episodes). Governor max streak 4 (one over the 3-sample limit, peak util 100% while the docker simulator rendered). Emergency pause now fires on the first breaching sample; applies from the next eval process.
- Precision audit (PAPER.md fix 3): the VLM and most expert weights are stored and updated in BF16 (LeRobot AdamW preset on the parameters, no fp32 master copy). Measured on full_25k step 25000: a step of 2e-5 is below half a BF16 ulp for 94.4% of decoder-layer 0-3 weights and 64.3% of SigLIP layer 3-6 weights, so H002 and H005 left most of the "unfrozen" weights unchanged. Both kills are reclassified as invalid (artefact), not negative results. At the peak lr 1e-4, 8.9% of expert BF16 weights cannot move, and the share grows as the cosine schedule decays. Next: fp32 master weights for trainable parameters, then rerun H002/H005 (card H007).
- Canonical confirm full_25k h10, seed 3000: 83.2%. Three seeds: 83.7% [81.3, 86.0] (1,500 episodes). Governor max streak 6 on this seed; the process started before the first-sample emergency pause, so the released-SmolVLA h10 run is the first test of that change. Breaches come from the docker simulator's rendering, outside the governed process.
- Canonical released SmolVLA h10, seed 1000: 85.0% (full_25k h10 on the same seed: 83.4%). The horizon gain is shared by the baseline; at matched horizon there is no lead so far. Per task the two are complementary: top drawer 56 vs 72 (ours), wooden cabinet 80 vs 52 (ours). Governor max streak 4 with the first-sample pause; the env step is now throttled too (from the next eval process).
- Canonical released SmolVLA h10, seeds 2000 and 3000: 84.8% and 85.6%. Three seeds: 85.1% [82.8, 87.5] (1,500 episodes), against 83.7% [81.3, 86.0] for full_25k h10. At matched horizon the full_25k configuration does not lead the released checkpoint. Wooden cabinet stays the weakest task for ours (52/46/48) and top drawer for released (56/56/62). Governor max streak 6 and 7: the env-step throttle did not remove the breaches (358 breaching samples, mean util 43.9%, peak 100%). The spikes sit inside single simulator or policy calls, which a between-call sleep cannot split; next step is to identify the process with nvidia-smi pmon during the h50 run.
- Governor diagnosis (nvidia-smi pmon, 60 s of the full_25k h50 run): the >90% bursts come from the policy process itself (compute, up to 94% for about 5 s per chunk inference); the docker renderers stay below 35% each. A sleep between calls cannot split one inference, and CUDA queues kernels asynchronously. Fix: forward pre-hooks on every transformer layer and block (policy and live perception models) that synchronise and sleep while a breach streak is open. Applies from h50 seed 2000.
- Canonical full_25k h50, seeds 1000 and 2000: 67.2% and 64.8% (h10 on the same seeds: 83.4% and 84.6%). Seed 3000 running.
- Governor: layer pre-hooks (159 layers) did not cut the streak (seed 1000 without hooks: max 3, 585 breaches; seed 2000 with hooks: max 6, 636 breaches). The hot section lies outside the hooked layers. The sampler now writes the main thread's stack to evolution/logs/gov_trace.log while a streak of 2 or more is open, from the next eval process (H006).
