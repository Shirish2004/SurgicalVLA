# Evolution ledger

## iter00 — baseline and profiling (2026-12-03)
- Baseline: `full_25k` seed0 step 25000, 76.8% LIBERO-Spatial (local simulator, 256 px, horizon 50, seeds 1000/2000).
- Profiling: all 232 failures are timeouts; perception is not the bottleneck (detection 0.999 on failures); failures cluster on 4 start locations (gap map G2). Perception 243 ms and policy 258 ms per chunk per environment.
- Infrastructure: GPU governor in the training and evaluation loops, storage budget, checkpoint GC (146.9 GB reclaimed).
- Known constraint violation: `/` has 1.1% free; the HuggingFace cache (48 GB) cannot move to the exFAT Seagate volume, which has no symlink support.
