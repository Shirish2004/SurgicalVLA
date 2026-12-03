#!/usr/bin/env bash
# 30k-step matched pair on LIBERO-Spatial (remote A100): the full model with every head and input,
# and SmolVLA (dense expert, no additions) under the identical recipe. Both run at once on one A100.
#   bash scripts/run_remote_30k.sh            # resumable: re-run to continue from the newest checkpoint
#   WHICH=full bash scripts/run_remote_30k.sh  # only one of them (full | smolvla)
set -u
cd "$(dirname "$0")/.."
WHICH=${WHICH:-"full smolvla"}
STEPS=${STEPS:-30000}
BATCH=${BATCH:-64}            # per step; effective batch = BATCH x ACCUM (identical for both models)
ACCUM=${ACCUM:-1}
TRAIN_VLM=${TRAIN_VLM:-1}     # 1: fine-tune the whole VLM (SigLIP + decoder), no LoRA; 0: frozen backbone
if [ "$TRAIN_VLM" = 1 ]; then VLM=(model.freeze_vision_encoder=false model.train_expert_only=false)
else VLM=(model.freeze_vision_encoder=true model.train_expert_only=true); fi
COMMON=(run.seed=0 run.steps=$STEPS model.scheduler_decay_steps=$STEPS run.batch_size=$BATCH run.grad_accum=$ACCUM "${VLM[@]}"
    dataset.episodes=configs/data/libero_libero_spatial_episodes.json dataset.val_fraction=0.0
    aux.sidecar_root=pseudolabels project.save_every=5000 run.keep_last=${KEEP_LAST:-2} smolvla_moe.vlm_lora_rank=0
    "smolvla_moe.vlm_lora_parts=['text']" smolvla_moe.moe_symmetry_break=none project.job_type=sft)
FULL=(smolvla_moe.moe_variant=upcycled smolvla_moe.object_input=objects smolvla_moe.aux_vision=true
    smolvla_moe.use_cot=true smolvla_moe.latent_cot=true smolvla_moe.cot_curriculum_steps=15000 aux.cot_traces=true
    smolvla_moe.orient_conditioning=both smolvla_moe.orient_object_axis=true smolvla_moe.anticipation=true
    smolvla_moe.subgoal=true smolvla_moe.indicators=true)
BASE=(smolvla_moe.moe_variant=dense smolvla_moe.object_input=none smolvla_moe.aux_vision=false
    smolvla_moe.use_cot=false smolvla_moe.latent_cot=false smolvla_moe.cot_curriculum_steps=0 aux.cot_traces=false
    smolvla_moe.orient_conditioning=none smolvla_moe.orient_object_axis=false smolvla_moe.anticipation=false
    smolvla_moe.subgoal=false smolvla_moe.indicators=false)

run() {  # name overrides...
    local name=$1; shift
    local out=outputs/libero_spatial/${name}_30k/seed0 resume=()
    ls -d $out/checkpoints/step_* >/dev/null 2>&1 && resume=(--resume latest)
    mkdir -p results/plan
    pixi run -e dev python scripts/train.py --config configs/benchmarks/libero/sft.yaml --repo_id lerobot/libero \
        "${resume[@]}" "$@" "${COMMON[@]}" run.ckpt_dir=$out hub.model_name=libero-spatial-${name}-30k-s0 \
        project.group=libero_spatial/${name}_30k project.run_name=libero_spatial-${name}-30k-s0 \
        > results/plan/${name}_30k.log 2>&1
    echo "$(date '+%F %T') ${name}_30k exit $?: $(ls -d $out/checkpoints/step_* 2>/dev/null | tail -1)"
}
for w in $WHICH; do
    case $w in
        full) run full "${FULL[@]}" & ;;
        smolvla) run smolvla "${BASE[@]}" & ;;
    esac
done
wait
