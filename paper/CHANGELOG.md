# Paper changelog

## 2026-12-04: rewrite to PAPER.md

- Framing: the gap is an interface shared by VLAs of every size (patch tokens in, open-loop chunks out); no performance claims about pi0, pi0.5 or OpenVLA, which we did not run. Title changed to "Which Signals Does a Small VLA Use?".
- Primary baseline is now the re-trained SmolVLA (same data and recipe); the released checkpoint is reported next to it. The control gap of the final model is in the abstract.
- Table I has both horizons (50 and 10) for every model, paired against the re-trained SmolVLA. Horizon-10 cells and the earlier configuration at horizon 50 print "--" until the canonical runs finish (queue: evolution/run_iter04.sh, run_iter05.sh).
- New "Reproducing the baseline" paragraph: published 90% (SmolVLA Table 2, verified 2026-12-04) vs our 64.5%, with the five protocol differences.
- New PCA figure and linear-probe table (paper/fig_pca.py, tools/feature_pca.py) with a label-shuffled control, paired bootstrap intervals and CKA; numbers print "--" until evolution/run_iter06.sh runs.
- New evolution table (Table IV): each measured weakness, the change, the deciding evaluation, the expected outcome and its status.
- Precision audit (tools/precision_audit.py): H002/H005 trained bfloat16 weights without an fp32 copy; at lr 2e-5 a step rounds away for 94.4% of decoder layers 0-3 and 64.3% of SigLIP layers 3-6. Both screens are reported as void, not negative.
- Removed: gradient-importance figure and the screening table (folded into Table IV and the refinement paragraph).
- Claims: every number comes from paper/main_numbers.tex or paper/pca_numbers.tex; tools/make_claims.py writes results/claims.json and flags hand-typed numbers.

## Claim status (results/claims.json)

- VERIFIED: final vs released (+4.4 [+0.5, +8.5]); re-trained control vs released; final vs control (-4.9 [-8.5, -1.4]); probes; precision audit.
- RUNNING: matched horizon study; earlier configuration at horizon 50 in the canonical simulator.
- PLANNED: PCA probes (queued), architecture changes in Table IV.
