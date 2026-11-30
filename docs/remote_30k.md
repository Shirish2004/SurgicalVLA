# 30k matched pair on the remote A100

| # | where | step | command |
|---|---|---|---|
| 1 | local | copy the code (branch bundle, no push needed) | `scp /media/protomate/Volume/shirish/Phd/SurgicalVLA/results/plan/svla_branch.bundle <remote>:~/` |
| 2 | remote | update the existing clone | `cd <repo> && git fetch ~/svla_branch.bundle feat/final-architecture-ablations:feat/final-architecture-ablations && git checkout feat/final-architecture-ablations` |
| 2b | remote | (no clone yet) | `git clone -b feat/final-architecture-ablations ~/svla_branch.bundle SurgicalVLA && cd SurgicalVLA` |
| 3 | remote | environment | `pixi install -e dev` |
| 4 | remote | logins (private cache, W&B) | `pixi run -e dev hf auth login` then `pixi run -e dev wandb login` |
| 5 | remote | pull the Spatial feature cache and the orientation cache | `pixi run -e dev hf download Shirish24/surgical-vla-cache --repo-type dataset --include "lerobot__libero/v3-dfd05ccb2f89/*" "lerobot__libero/orient-v1-8641ca41587a/*" --local-dir pseudolabels` |
| 6 | remote | (optional) local dataset copy, otherwise it streams from the HF cache | `pixi run -e dev hf download lerobot/libero --repo-type dataset --local-dir data/libero` |
| 7 | remote | check before launching | `ls pseudolabels/lerobot__libero/` → `v3-dfd05ccb2f89  orient-v1-8641ca41587a`; `nvidia-smi` |
| 8 | remote | launch both runs (full + SmolVLA, in parallel, resumable) | `nohup bash scripts/run_remote_30k.sh > results/plan/remote_30k.log 2>&1 &` |
| 9 | remote | monitor | `tail -f results/plan/full_30k.log` · `tail -f results/plan/smolvla_30k.log` · `ls outputs/libero_spatial/*_30k/seed0/checkpoints` |
| 10 | remote | resume after an interruption | run step 8 again (continues from the newest checkpoint) |
| 11 | local | download when both have `step_30000` | `for m in full smolvla; do rsync -av --exclude 'trainer_state.pt' <remote>:<repo>/outputs/libero_spatial/${m}_30k/seed0/ /media/protomate/Volume/shirish/Phd/SurgicalVLA/outputs/libero_spatial/${m}_30k/seed0/; done` |

Notes
- Both runs use the Stage-1 recipe exactly: batch 16 × 2 accumulation, all 432 Spatial demos, seed 0, LR decayed over 30k, checkpoints every 5k. Only the model switches differ.
- Full model = object tokens, auxiliary vision heads, explicit→latent CoT (curriculum 15k), upcycled MoE, orientation (token + FiLM + object axis), anticipation, sub-goals, indicators.
- Each run also pushes its final checkpoint to the Hub (private): `Shirish24/libero-spatial-full-30k-s0` and `Shirish24/libero-spatial-smolvla-30k-s0`. This is an alternative to the rsync in step 11.
- Step 11 skips the optimizer state. To keep resuming on the remote, leave it there.
