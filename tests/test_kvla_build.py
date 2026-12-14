import math

import numpy as np
import pytest
import torch

from surgicalvla.kvla import KVLA, KVLAConfig, TinyBackbone
from surgicalvla.kvla.classical import ClassicalTokens, mask_moments, specular_mask
from surgicalvla.kvla.data import ActionSpace, calibrate, collate, episode_labels, to_env_action, to_model_action
from surgicalvla.kvla.indicators import compute_indicators
from surgicalvla.kvla.prior import kinematic_prior
from surgicalvla.kvla.recap import RecapConfig
from surgicalvla.kvla.runner import KVLARunner
from surgicalvla.kvla.se3 import compose_chunk, geodesic_angle, matrix_to_axis_angle, relative_chunk, so3_exp
from surgicalvla.kvla.train import latest, lr_lambda, param_groups, save, trainable_state


def synthetic_episode(t=60, pos_unit=0.01, rot_unit=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(t, 7, generator=g) * 0.5
    a[:, 6] = torch.where(torch.arange(t) > t // 2, 1.0, -1.0)
    p, r = torch.zeros(3), torch.eye(3)
    states = []
    for k in range(t):
        width = 0.08 if a[k, 6] < 0 else 0.01
        states.append(torch.cat([p, matrix_to_axis_angle(r), torch.tensor([width / 2, -width / 2])]))
        p = p + a[k, :3] * pos_unit
        r = so3_exp(a[k, 3:6] * rot_unit) @ r
    return torch.stack(states), a


def test_world_frame_chunk_roundtrip():
    p0, r0 = torch.randn(2, 3), so3_exp(torch.randn(2, 3))
    p, r = torch.randn(2, 5, 3), so3_exp(torch.randn(2, 5, 3))
    dp, dr = relative_chunk(p0, r0, p, r, world=True)
    p2, r2 = compose_chunk(p0, r0, dp, dr, world=True)
    assert torch.allclose(r2, r, atol=1e-4) and torch.allclose(p2, p, atol=1e-5)


def test_calibration_recovers_units():
    s, a = synthetic_episode()
    space = calibrate([s], [a])
    assert abs(space.pos_unit - 0.01) < 1e-4 and abs(space.rot_unit - 0.1) < 5e-3
    assert abs(space.grip_width - 0.08) < 1e-6


def test_action_conversion_roundtrip():
    space = ActionSpace(0.01, 0.1, 0.08, True)
    a = torch.randn(4, 7) * 0.5
    a[:, 6] = torch.tensor([-1.0, 1.0, 1.0, -1.0])
    back = to_env_action(to_model_action(a, space), space)
    assert torch.allclose(back, a, atol=1e-4)


def test_prior_in_action_units_replays_motion():
    s, a = synthetic_episode()
    space = calibrate([s], [a])
    p0, r0 = s[:1, :3], so3_exp(s[:1, 3:6])
    goal_p, goal_r = s[10:11, :3], so3_exp(s[10:11, 3:6])
    prior = kinematic_prior(p0, r0, goal_p, goal_r, 10, pos_unit=space.pos_unit, world=True)
    p, r = compose_chunk(p0, r0, prior[..., :3] * space.pos_unit, prior[..., 3:9], world=True)
    assert torch.allclose(p[:, -1], goal_p, atol=1e-4) and geodesic_angle(r[:, -1], goal_r).max() < 1e-3


def test_episode_labels_shapes():
    s, _ = synthetic_episode()
    lab = episode_labels(s, 50, ActionSpace(0.01, 0.1, 0.08))
    assert lab["target_pos"].shape == (60, 3) and lab["mode"].shape == (60,)
    assert lab["gripper"][0] < 0.1 and lab["gripper"][-1] > 0.8


def test_mask_moments_axis_and_centroid():
    h = w = 64
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    ang = math.radians(30)
    u = (xs - 0.2) * math.cos(ang) + (ys + 0.1) * math.sin(ang)
    v = -(xs - 0.2) * math.sin(ang) + (ys + 0.1) * math.cos(ang)
    m = (u / 0.5) ** 2 + (v / 0.1) ** 2 <= 1
    f = mask_moments(m[None])
    assert abs(float(f[0, 2]) - 0.2) < 0.02 and abs(float(f[0, 3]) + 0.1) < 0.02
    theta = 0.5 * math.atan2(float(f[0, 5]), float(f[0, 4]))
    assert abs(theta - ang) < 0.03 and float(f[0, 6]) > 0.8
    assert mask_moments(torch.zeros(1, 8, 8)).abs().sum() == 0


def test_specular_mask_picks_white_highlights():
    img = torch.zeros(1, 3, 4, 4)
    img[..., 0, 0] = 1.0
    img[0, 0, 1, 1] = 1.0
    m = specular_mask(img)
    assert bool(m[0, 0, 0]) and not bool(m[0, 1, 1])


def test_classical_tokens_zero_init_and_masks():
    ct = ClassicalTokens(32, max_masks=4)
    imgs, masks = torch.rand(2, 2, 3, 32, 32), torch.rand(2, 2, 3, 32, 32) > 0.5
    t = ct(torch.randn(2, 9), imgs, masks)
    assert t.shape == (2, 1 + 2 * 4, 32)
    assert ct(torch.randn(2, 9), imgs).shape == (2, 1 + 2, 32)
    assert torch.allclose(t[:, 0], torch.zeros_like(t[:, 0]))


def tiny_model(**kw):
    cfg = KVLAConfig(action_dim=10, horizon=8, expert_width=32, expert_layers=1, expert_heads=4, **kw)
    return KVLA(cfg, TinyBackbone(width=32, vocab=128, state_dim=8, layers=1, heads=4))


def test_classical_tokens_extend_prefix():
    m = tiny_model()
    b = {"images": torch.rand(2, 2, 3, 32, 32), "tokens": torch.randint(0, 100, (2, 5)),
         "token_mask": torch.ones(2, 5, dtype=torch.bool), "state": torch.randn(2, 8), "eef_pos": torch.zeros(2, 3),
         "eef_rot": torch.eye(3).expand(2, 3, 3)}
    prefix, mask = m.encode(b)
    assert prefix.shape[1] == mask.shape[1] == 2 * 4 + 5 + 1 + 1 + 2


def test_param_groups_and_checkpoint_roundtrip(tmp_path):
    m = tiny_model()
    groups = {g["name"]: g for g in param_groups(m, {"lr": 1e-3, "lr_vlm": 1e-5})}
    assert groups["vlm"]["lr"] == 1e-5 and groups["head"]["lr"] == 1e-3
    for p in m.backbone.parameters():
        p.requires_grad_(False)
    state = trainable_state(m)
    assert not any(k.startswith("backbone.encoder") for k in state) and "action_mean" in state
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    for step in (1, 2, 3):
        save(tmp_path, step, m, opt, sched, {"x": 1}, {}, keep=2)
    assert latest(tmp_path).name == "step_3"
    assert not (tmp_path / "checkpoints/step_1/state.pt").exists() and (tmp_path / "checkpoints/step_1/model.pt").exists()
    m2 = tiny_model()
    m2.load_state_dict(torch.load(latest(tmp_path) / "model.pt", weights_only=False)["model"], strict=False)
    assert torch.equal(m2.expert.action_out.weight, m.expert.action_out.weight)


def test_lr_schedule():
    assert lr_lambda(0, 10, 100) == pytest.approx(0.1)
    assert lr_lambda(10, 10, 100) == pytest.approx(1.0)
    assert lr_lambda(100, 10, 100) == pytest.approx(0.1)


def test_compute_indicators_per_episode():
    from surgicalvla.kvla.recap import Episode, episode_targets

    eps = [Episode(0, 20, True), Episode(0, 40, True), Episode(1, 30, True)]
    rewards, returns = episode_targets(eps, RecapConfig())
    labels = {"episode": torch.cat([torch.full((e.length,), i) for i, e in enumerate(eps)]),
              "frame": torch.cat([torch.arange(e.length) for e in eps]),
              "task": torch.cat([torch.full((e.length,), e.task) for e in eps]), "reward": torch.cat(rewards)}
    res = compute_indicators(labels, torch.cat(returns), RecapConfig(n_step=5, top_fraction=0.4))
    assert res["indicator"].shape == (90,) and set(res["thresholds"]) == {0, 1}
    assert set(res["indicator"].unique().tolist()) <= {1, 2}


class FakeTok:
    def __call__(self, text, padding=None, truncation=None, max_length=8, return_tensors=None):
        n = len(text)
        return {"input_ids": torch.ones(n, max_length, dtype=torch.long), "attention_mask": torch.ones(n, max_length, dtype=torch.long)}


def test_collate():
    items = [{"task": "pick", "x": torch.zeros(2), "row": 3}, {"task": "place", "x": torch.ones(2), "row": 4}]
    b = collate(items, FakeTok(), 6)
    assert b["tokens"].shape == (2, 6) and b["x"].shape == (2, 2) and b["task"] == ["pick", "place"]


def test_runner_emits_env_actions_and_replans():
    m = tiny_model().eval()
    space = ActionSpace(0.01, 0.1, 0.08, True)
    run = KVLARunner(m, space, FakeTok(), n_exec=3, steps=2, max_tokens=5)
    obs = {"agentview": np.zeros((32, 32, 3), np.uint8), "eye_in_hand": np.zeros((32, 32, 3), np.uint8)}
    pos = np.array([0, 0, 0, 0, 0, 0, 0.04, -0.04], np.float32)
    acts = [run.act(obs, pos, "pick") for _ in range(7)]
    assert all(a.shape == (7,) and np.isfinite(a).all() for a in acts)
    assert run.calls == 3 and all(a[6] in (-1.0, 1.0) for a in acts)


def test_euler_roundtrip_and_surgvla_state_chunks():
    from surgicalvla.kvla.data import (ActionSpace, chunk_from_states, euler_xyz_to_matrix, matrix_to_euler_xyz,
                                       states_from_chunk)

    e = torch.tensor([[-1.5708, 0.001, 1.36], [0.3, -0.2, -2.5]])
    assert torch.allclose(matrix_to_euler_xyz(euler_xyz_to_matrix(e)), e, atol=1e-4)
    space = ActionSpace(1.0, 1.0, 0.698, True, "euler_xyz", "angle", "states", 1e-3)
    s = torch.zeros(1, 6, 7)
    s[..., :3] = torch.linspace(0, 0.1, 6)[None, :, None] + torch.tensor([2.5, 0.2, 3.6])
    s[..., 3] = -1.5708
    s[..., 5] = torch.linspace(1.36, 0.3, 6)
    s[..., 6] = torch.tensor([0.0, 0.2, 0.4, 0.698, 0.698, 0.1])
    chunk = chunk_from_states(s, space)
    assert chunk.shape == (1, 5, 10)
    back = states_from_chunk(s[:, 0], chunk, space)
    assert torch.allclose(back, s[:, 1:], atol=1e-4)
