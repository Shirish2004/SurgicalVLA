import torch

from surgicalvla.modules.configuration_smolvla_moe import SmolVLAMoEConfig
from tests.test_smolvla_moe import make_batch, make_config, make_model, to_model_inputs

HZ = [2, 4]


def _demo(b=2, h=len(HZ)):
    rot = torch.tensor([1.0, 0, 0, 0, 1, 0])
    return {"demo.future_pos": torch.randn(b, h, 3) * 0.01, "demo.future_rot6d": rot.expand(b, h, 6).clone(),
            "demo.grip_event": torch.zeros(b, h), "demo.horizon_valid": torch.ones(b, h), "demo.rot_valid": torch.ones(b),
            "demo.progress": torch.rand(b), "demo.phase": torch.zeros(b, dtype=torch.long),
            "demo.subgoal_pos": torch.zeros(b, 3), "demo.subgoal_rot6d": rot.expand(b, 6).clone(),
            "demo.time_to_subgoal": torch.rand(b), "demo.subgoal_phase": torch.ones(b, dtype=torch.long),
            "demo.subgoal_complete": torch.ones(b), "demo.memory": torch.zeros(b, 7), "demo.valid": torch.ones(b)}


def _v2(**kw):
    base = dict(anticipation=True, subgoal=True, indicators=True, anticipation_horizons=HZ, orient_conditioning="both",
                proprio_rot_slice=[0, 3], proprio_rot_format="axis_angle", planner_width=16, planner_heads=4,
                rotation_action_dims=[3, 4], fm_rot_weight=2.0)
    return make_config(**{**base, **kw})


def test_every_switch_off_leaves_the_model_unchanged():
    cfg = make_config()
    model = make_model(cfg)
    assert model.planner is None and model.film is None and model.orient_token is None
    batch = make_batch(cfg)
    out = model(**to_model_inputs(model, batch))
    assert model._suffix_ctx is None and not any(k.startswith(("antic", "subgoal", "ind_", "orient")) for k in out)


def test_full_v2_trains_every_new_loss_and_feeds_tokens_to_the_expert():
    cfg = _v2()
    model = make_model(cfg)
    model.train()
    batch = make_batch(cfg)
    out = model(**to_model_inputs(model, batch, demo=_demo()))
    for k in ("antic_pos_loss", "antic_grip_loss", "orient_future_rot_loss", "subgoal_phase_loss", "ind_progress_loss",
              "fm_rot", "fm_dim/0"):
        assert k in out and torch.isfinite(out[k])
    assert model._suffix_ctx.shape[1] == len(HZ) + 1 + 1
    out["loss"].backward()
    assert model.planner.queries.grad is not None and model.orient_token.weight.grad is not None
    assert model.film.net[-1].weight.grad is not None


def test_inference_carries_memory_and_logs_indicators():
    cfg = _v2()
    model = make_model(cfg)
    batch = make_batch(cfg)
    kw = to_model_inputs(model, batch)
    model.sample_actions(kw["images"], kw["img_masks"], kw["lang_tokens"], kw["lang_masks"], kw["state"], objects=kw["objects"])
    assert model._plan_memory.shape == (2, 7) and {"progress", "stall", "phase"} <= set(model.last_indicators)
    model.reset_cot()
    assert model._plan_memory is None


def test_planner_probes_change_the_actions():
    cfg = _v2(orient_conditioning="none")
    model = make_model(cfg)
    with torch.no_grad():
        model.planner.fb_antic.weight.normal_()
    batch = make_batch(cfg)
    kw = to_model_inputs(model, batch)
    noise = torch.randn(2, cfg.chunk_size, cfg.max_action_dim)
    args = (kw["images"], kw["img_masks"], kw["lang_tokens"], kw["lang_masks"], kw["state"])
    base = model.sample_actions(*args, objects=kw["objects"], noise=noise)
    model.config.planner_ablation = "zero"
    model.reset_cot()
    zeroed = model.sample_actions(*args, objects=kw["objects"], noise=noise)
    assert not torch.allclose(base, zeroed)


def test_orientation_probe_changes_the_actions():
    cfg = _v2(anticipation=False, subgoal=False, indicators=False)
    model = make_model(cfg)
    batch = make_batch(cfg)
    kw = to_model_inputs(model, batch)
    noise = torch.randn(2, cfg.chunk_size, cfg.max_action_dim)
    args = (kw["images"], kw["img_masks"], kw["lang_tokens"], kw["lang_masks"], kw["state"])
    base = model.sample_actions(*args, objects=kw["objects"], noise=noise)
    model.config.orient_ablation = "zero"
    zeroed = model.sample_actions(*args, objects=kw["objects"], noise=noise)
    assert not torch.allclose(base, zeroed)


def test_moe_symmetry_breaking_makes_experts_differ():
    model = make_model(make_config(moe_symmetry_break="noise"))
    layer = model._moe_layers[0]
    a, b = layer.routed_experts[0].gate_proj.weight, layer.routed_experts[1].gate_proj.weight
    assert not torch.allclose(a, b) and layer.router.weight.abs().sum() > 0
    plain = make_model(make_config())._moe_layers[0]
    assert torch.allclose(plain.routed_experts[0].gate_proj.weight, plain.routed_experts[1].gate_proj.weight)


def test_aux_losses_ramp_in_after_the_warmup():
    model = make_model(make_config(aux_warmup_steps=10, aux_ramp_steps=10))
    assert model.loss_weights()["phase_loss"] == 0 and model.loss_weights()["fm_loss"] == 1
    model.train_steps.fill_(15)
    assert abs(model.loss_weights()["phase_loss"] - 0.5 * model.config.phase_loss_weight) < 1e-9


def test_config_rejects_bad_v2_settings():
    import pytest

    with pytest.raises(ValueError):
        SmolVLAMoEConfig(orient_conditioning="sideways")
    with pytest.raises(ValueError):
        SmolVLAMoEConfig(proprio_rot_format="axis_angle", proprio_rot_slice=[3])
    with pytest.raises(ValueError):
        SmolVLAMoEConfig(orient_ablation="shuffle")
