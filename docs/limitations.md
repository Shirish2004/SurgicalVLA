# Limitations and open issues

Read this before quoting a number or a claim. Scope: SurgicalVLA-K on surgical benchmarks.

## Not yet validated

| Component | Status |
|---|---|
| Kinematic-prior flow (KPFM) | Built and trained; offline the policy beats its own prior on end error from step 500. No ablation against the Gaussian source yet (K2/K3 in `sota_plan.md` §4). |
| Classical tokens | Zero-initialised and on; no zeroing probe yet. |
| Target and mode heads | Trained on self-derived labels; their effect on success is not measured. |
| Safety filter, adaptive executed horizon | Implemented and unit-tested; off in the first runs (`max_step` 1e9, fixed 10 executed steps). |
| RECAP (value model, advantage indicator, guidance) | Implemented; needs rollouts. First runs are precision SFT with every frame positive. |
| Full VLM fine-tuning | Queued as a matched comparison against LoRA r32 on level 2-1. |

## Open

| Limitation | Plan |
|---|---|
| **No benchmark number yet.** The oracle gate and the SmolVLA reproduction (Gate M0) have not run. | `sota_plan.md` §13, actions 2–5 |
| **Rendering gap.** The dataset was rendered in the PyBullet GUI (with shadows); headless evaluation uses the EGL renderer, whose lighting differs. | Install Xvfb and render through the GUI path, or add lighting augmentation; measure the success difference on the oracle and on one checkpoint |
| **Released gripper adapter.** The released eval binarises `action[6] − 0.3`, so a model that outputs the dataset's jaw *delta* (mostly 0) always commands "closed". SurgicalVLA-K sends the gripper as open (+1) or closed (−1) from its predicted jaw closure through the same adapter. | State this in every table; report the released-adapter variant for comparison |
| **Released assets.** `Vein.urdf` and `Spleen.urdf` name meshes (`静脉.stl`, `脾脏.stl`) that the repo ships as `Vein.stl` and `Spleen.stl`. Copies under the expected names were added to the staged checkout. | Record the simulator commit plus this fix in every run manifest |
| **Data licence.** The SurgVLA dataset and code declare no licence. | Permission request ([`surgvla_permission_request.md`](surgvla_permission_request.md)) or MIT SurRoL regeneration; no released weights until one route is closed |
| **Overfitting.** 300 episodes per level; 12k steps is about 40 epochs. | Best checkpoint by validation end error (`checkpoints/best`); watch validation from 5k |
| **Validation split.** Held out by episode; the same tasks appear in training. | Cross-level transfer (L1 → L2) and the language probe for generalisation claims |
| **GPU sharing.** The governor throttles on total device memory, so other programs on the GPU slow training. | Run long jobs when the GPU is otherwise idle |
