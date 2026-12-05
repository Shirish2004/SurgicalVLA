"""SmolVLA config + object-6D tokens, async CoT, phase MoE, ReinFlow."""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

PHASE_NAMES = ("approach", "grasp", "reorient", "handover")


@PreTrainedConfig.register_subclass("smolvla_moe")
@dataclass
class SmolVLAMoEConfig(SmolVLAConfig):
    """SmolVLA + object-6D tokens + CoT + phase-conditioned MoE."""

    # --- object-centric 6-D stream ---------------------------------------
    num_object_tokens: int = 4
    obj_sam_feat_dim: int = 256
    obj_pose_dim: int = 13  # [x1, y1, x2, y2, tx, ty, tz, r1..r6]
    num_objects: int = 2  # padded object slots (1 for single-arm, 2 for handover)
    obj_fourier_bands: int = 16
    obj_dropout: float = 0.15
    obj_jitter_translation: float = 0.01
    obj_jitter_rotation: float = 0.02
    obj_tracker_mode: str = "passthrough"  # passthrough | cached | mock | live
    # Past-only object tokens from frozen perception (surgicalvla.perception.object_inputs):
    #   none:    no object tokens
    #   objects: the top `obj_candidates` instances of the target phrase + the end effector,
    #            one token each (DINOv2 feature pooled in the SAM 3 mask; box, centroid, depth, score)
    #   grid:    control with the same encoders and token count but no object structure (2x2 grid)
    # Setting it fixes obj_sam_feat_dim (= aux_feat_dim), obj_pose_dim (8), num_objects and the
    # per-object token layout. Training reads the features from the cache; evaluation computes
    # them live from the current frame (attach_live_perception).
    object_input: str = "none"
    obj_candidates: int = 3
    obj_grippers: int = 1  # end effectors given as objects (2 for bimanual robots)
    obj_token_layout: str = "pooled"  # pooled: num_object_tokens shared slots; per_object: one token per object
    # evaluation-only probe of how much the policy uses the object tokens: zero | shuffle
    object_token_ablation: str = "none"
    # evaluation-only probes of the MoE and the latent reasoning tokens (never set for training):
    #   moe_routing_ablation: shared_only drops every routed expert (shared expert only);
    #                         random replaces the router's top-k choice by a uniformly random one
    #   latent_cot_ablation:  drop removes the latent reasoning tokens from the prefix
    moe_routing_ablation: str = "none"
    latent_cot_ablation: str = "none"

    # --- asynchronous System-2 chain of thought --------------------------
    use_cot: bool = True
    cot_max_tokens: int = 48
    cot_refresh_interval: int = 10
    cot_loss_weight: float = 0.1
    cot_prompt: str = "<cot> phase:"
    cot_stop: str = "</cot>"
    # Number of leading VLM layers whose K/V the action expert cross-attends to.
    # SmolVLA pairs expert layer i with VLM layer i (``get_model_layers``), so any value
    # below ``num_vlm_layers`` would skip expert layers and break the pretrained function.
    # Only the full depth is valid; ``0``/``-1`` resolve to it. Kept for config round-trip.
    expert_cross_attn_vlm_layers: int = 0

    # --- phase-conditioned MoE action expert -----------------------------
    # upcycled: 1 shared + top-k of E full-width copies of the dense FFN ((shared + k) x dense compute)
    # matched:  experts of width dense / (shared + k), random row-slices: active compute = one dense FFN
    # dense:    no MoE (the original dense FFN)
    # dense_param_matched: one dense FFN widened to the MoE's total parameters (zero-init extra rows)
    moe_variant: str = "upcycled"
    num_experts: int = 4
    num_shared_experts: int = 1
    moe_top_k: int = 2
    moe_aux_loss_weight: float = 0.01
    phase_loss_weight: float = 0.1
    num_phases: int = 4
    phase_names: tuple[str, ...] = PHASE_NAMES

    # --- auxiliary 6-D pose head -----------------------------------------
    pose_aux_loss_weight: float = 0.2
    pose_target_dim: int = 9  # relative translation (3) + continuous rotation (6)

    # --- label-free auxiliary vision targets (training only, experimental) ---
    aux_vision: bool = False
    aux_feat_dim: int = 384  # DINOv2-S
    # what the heads read: "expert" (mean action-expert output; trainable even with a frozen VLM)
    # or "prefix" (mean VLM prefix; only reaches trainable prefix inputs while the VLM is frozen)
    aux_source: str = "expert"

    # --- VLM adaptation (docs/vlm_changes.md) --------------------------------
    # LoRA on the frozen VLM: rank 0 = off. "text" adapts the 16 decoder layers' attention and
    # MLP projections, "vision" the SigLIP encoder. Lets auxiliary, CoT and phase losses (and
    # the action loss) change the prefix features while the pretrained weights stay frozen.
    vlm_lora_rank: int = 0
    vlm_lora_alpha: float = 16.0
    vlm_lora_parts: list[str] = field(default_factory=lambda: ["text"])
    vlm_unfreeze: list[str] = field(default_factory=list)
    aux_feat_weight: float = 0.1
    aux_motion_weight: float = 0.1
    aux_track_weight: float = 0.1
    aux_rel_weight: float = 0.02  # weakest pseudo-label (docs/pseudolabel_quality.md)

    # --- latent chain of thought (experimental) ------------------------------
    latent_cot: bool = False
    latent_cot_tokens: int = 4
    latent_cot_horizon: int = 10  # frames ahead whose visual latent the tokens predict
    latent_cot_weight: float = 0.1
    latent_ema_decay: float = 0.99
    # Explicit -> latent curriculum: probability of feeding the explicit CoT text decays
    # linearly from 1 to 0 over this many training steps (0 disables the curriculum).
    cot_curriculum_steps: int = 0

    # --- v2: proprio layout (benchmark property; rot_format none disables every orientation term) ---
    proprio_pos_slice: list[int] = field(default_factory=list)
    proprio_rot_slice: list[int] = field(default_factory=list)
    proprio_rot_format: str = "none"  # axis_angle | quat | none
    rotation_action_dims: list[int] = field(default_factory=list)
    fm_rot_weight: float = 1.0  # flow-loss weight on rotation_action_dims (1 = unweighted)

    # --- v2: orientation-aware conditioning (docs/anticipatory_arch_plan.md §4) ---
    orient_conditioning: str = "none"  # none | tokens | film | both
    orient_object_axis: bool = False  # object axis descriptors from the orientation cache / live extractor
    orient_dim: int = 11
    orient_rot_weight: float = 0.1

    # --- v2: planner (anticipation, hindsight sub-goals, indicators) ---
    anticipation: bool = False
    anticipation_horizons: list[int] = field(default_factory=lambda: [5, 10, 25, 50])
    anticipation_feedback: bool = True
    anticipation_stopgrad: bool = False
    anticipation_weight: float = 0.1
    subgoal: bool = False
    subgoal_feedback: bool = True
    subgoal_weight: float = 0.1
    indicators: bool = False
    indicator_weight: float = 0.1
    planner_width: int = 512
    planner_layers: int = 2
    planner_heads: int = 8
    # evaluation-only probes of the fed-back planner tokens: zero | shuffle (across the batch)
    planner_ablation: str = "none"
    # evaluation-only probe of the orientation context (FiLM input and orientation token): zero
    orient_ablation: str = "none"

    # --- v2: MoE symmetry breaking and router diversity ---
    moe_symmetry_break: str = "none"  # none | noise | reinit
    moe_symmetry_noise: float = 0.02
    # router diversity: per-token routing entropy (want low: decisive) + batch usage entropy below 0.9 (want balanced)
    moe_diversity_weight: float = 0.0

    # --- v2: staged curriculum (flow matching alone, then the auxiliary losses ramp in) ---
    aux_warmup_steps: int = 0
    aux_ramp_steps: int = 0

    # --- ReinFlow / online RL --------------------------------------------
    use_reinflow: bool = False
    reinflow_min_std: float = 0.01
    reinflow_max_std: float = 0.15

    # --- integration with the existing SurgicalVLA training loop ---------
    # ``Trainer``/``chunk_metrics`` use this to exclude the gripper from smoothness
    # statistics; it does not change the model graph.
    gripper_dims: list[int] = field(default_factory=lambda: [6])

    # --- v3: termination / conditional next-subgoal, orientation boundary, language contrast ---
    termination: bool = False
    termination_window: int = 10
    termination_weight: float = 0.1
    termination_gate_subgoal: bool = True
    halt_on_done: bool = False
    halt_threshold: float = 0.9
    halt_patience: int = 2
    orient_boundary: bool = False
    orient_boundary_weight: float = 0.1
    orient_boundary_quantile: float = 0.995
    orient_boundary_margin_deg: float = 5.0
    orient_boundary_project: bool = False
    rot_action_scale: float = 0.5
    lang_contrast_weight: float = 0.0
    lang_contrast_margin: float = 0.05
    lang_film: bool = False
    planner_memory_lags: list[int] = field(default_factory=list)
    planner_memory_mode: str = "lag"
    consensus_samples: int = 1
    consensus_horizon: int = 10
    lang_film_width: int = 256

    @property
    def uses_planner(self) -> bool:
        return self.anticipation or self.subgoal or self.indicators or self.orient_conditioning != "none"

    @property
    def uses_demo_targets(self) -> bool:
        return self.uses_planner or self.termination or self.orient_boundary

    @property
    def uses_orientation(self) -> bool:
        return self.orient_conditioning != "none" and self.proprio_rot_format != "none"

    @property
    def observation_delta_indices(self) -> list:
        # the latent CoT target needs the frame `latent_cot_horizon` steps ahead
        return [0, self.latent_cot_horizon] if self.latent_cot else [0]

    def __post_init__(self):
        super().__post_init__()
        if self.object_input not in ("none", "objects", "grid"):
            raise ValueError(f"unknown object_input {self.object_input!r}")
        if self.aux_source not in ("expert", "prefix"):
            raise ValueError(f"unknown aux_source {self.aux_source!r}")
        if self.vlm_lora_rank < 0 or not set(self.vlm_lora_parts) <= {"text", "vision"}:
            raise ValueError(f"bad VLM LoRA settings: rank {self.vlm_lora_rank}, parts {self.vlm_lora_parts}")
        if self.object_token_ablation not in ("none", "zero", "shuffle"):
            raise ValueError(f"unknown object_token_ablation {self.object_token_ablation!r}")
        if self.moe_routing_ablation not in ("none", "shared_only", "random"):
            raise ValueError(f"unknown moe_routing_ablation {self.moe_routing_ablation!r}")
        if self.latent_cot_ablation not in ("none", "drop"):
            raise ValueError(f"unknown latent_cot_ablation {self.latent_cot_ablation!r}")
        if self.object_input != "none":
            self.obj_sam_feat_dim = self.aux_feat_dim
            self.obj_pose_dim = 8
            self.num_objects = self.obj_candidates + self.obj_grippers if self.object_input == "objects" else 4
            self.obj_token_layout = "per_object"
            self.num_object_tokens = self.num_objects
        if self.orient_conditioning not in ("none", "tokens", "film", "both"):
            raise ValueError(f"unknown orient_conditioning {self.orient_conditioning!r}")
        if self.proprio_rot_format not in ("axis_angle", "quat", "none"):
            raise ValueError(f"unknown proprio_rot_format {self.proprio_rot_format!r}")
        if self.proprio_rot_format != "none" and len(self.proprio_rot_slice) != 2:
            raise ValueError("proprio_rot_slice must be [start, end] when proprio_rot_format is set")
        if self.planner_ablation not in ("none", "zero", "shuffle"):
            raise ValueError(f"unknown planner_ablation {self.planner_ablation!r}")
        if self.orient_ablation not in ("none", "zero"):
            raise ValueError(f"unknown orient_ablation {self.orient_ablation!r}")
        if self.moe_symmetry_break not in ("none", "noise", "reinit"):
            raise ValueError(f"unknown moe_symmetry_break {self.moe_symmetry_break!r}")
        if self.orient_object_axis and self.object_input != "objects":
            raise ValueError("orient_object_axis needs object_input: objects")
        if self.moe_variant not in ("upcycled", "matched", "dense", "dense_param_matched"):
            raise ValueError(f"unknown moe_variant {self.moe_variant!r}")
        if self.num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {self.num_experts}")
        if self.num_shared_experts < 1:
            raise ValueError(f"num_shared_experts must be >= 1, got {self.num_shared_experts}")
        if not 1 <= self.moe_top_k <= self.num_experts:
            raise ValueError(
                f"moe_top_k must be in [1, num_experts={self.num_experts}], got {self.moe_top_k}"
            )
        if self.num_phases != len(self.phase_names):
            raise ValueError(
                f"num_phases ({self.num_phases}) must match len(phase_names) ({len(self.phase_names)})"
            )
        if self.reinflow_min_std <= 0 or self.reinflow_max_std < self.reinflow_min_std:
            raise ValueError(
                "expected 0 < reinflow_min_std <= reinflow_max_std, got "
                f"({self.reinflow_min_std}, {self.reinflow_max_std})"
            )
        if self.expert_cross_attn_vlm_layers <= 0:
            self.expert_cross_attn_vlm_layers = self.num_vlm_layers
        if self.expert_cross_attn_vlm_layers != self.num_vlm_layers:
            raise ValueError(
                f"expert_cross_attn_vlm_layers={self.expert_cross_attn_vlm_layers} != num_vlm_layers="
                f"{self.num_vlm_layers}: SmolVLA interleaves expert and VLM layers one-to-one, so a "
                "shallower cross-attention depth would skip action-expert layers. Reduce "
                "num_vlm_layers instead."
            )
