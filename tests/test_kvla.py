import math

import pytest
import torch

from surgicalvla.kvla import KVLA, KVLAConfig, SafetyLimits, TinyBackbone, filter_chunk
from surgicalvla.kvla.fast import DCTActionTokenizer
from surgicalvla.kvla.flow import NULL, POSITIVE, euler_sample, guided
from surgicalvla.kvla.labels import self_modes, self_targets
from surgicalvla.kvla.prior import kinematic_path, kinematic_prior, min_jerk
from surgicalvla.kvla.recap import Episode, RecapConfig, ValueModel, advantages, episode_targets, indicators
from surgicalvla.kvla.safety import GripperTrigger, cbf_sphere, cone_project, execute_steps
from surgicalvla.kvla.se3 import compose_chunk, geodesic_angle, matrix_to_rot6d, relative_chunk, rot6d_to_matrix, so3_exp, so3_log
from surgicalvla.kvla.value import DistributionalValueHead, nstep_advantage, two_hot

H, A = 8, 10


def rand_rot(b):
    return so3_exp(torch.randn(b, 3))


def make_batch(b=3, horizon=H):
    torch.manual_seed(0)
    return {
        "images": torch.rand(b, 2, 3, 32, 32),
        "tokens": torch.randint(0, 100, (b, 5)),
        "token_mask": torch.ones(b, 5, dtype=torch.bool),
        "state": torch.randn(b, 8),
        "eef_pos": torch.randn(b, 3) * 0.1,
        "eef_rot": rand_rot(b),
        "gripper": torch.zeros(b),
        "action": torch.randn(b, horizon, A) * 0.01,
        "target_pos": torch.randn(b, 3) * 0.1,
        "target_rot6d": matrix_to_rot6d(rand_rot(b)),
        "mode": torch.randint(0, 6, (b,)),
    }


def make_model(**kw):
    cfg = KVLAConfig(action_dim=A, horizon=H, expert_width=64, expert_layers=2, expert_heads=4, **kw)
    return KVLA(cfg, TinyBackbone(width=64, vocab=128, state_dim=8, patch=16, layers=1, heads=4))


def test_so3_roundtrip():
    w = torch.randn(5, 3) * 0.8
    assert torch.allclose(so3_log(so3_exp(w)), w, atol=1e-4)
    r = rand_rot(4)
    assert torch.allclose(rot6d_to_matrix(matrix_to_rot6d(r)), r, atol=1e-5)


def test_relative_chunk_inverts_compose():
    p0, r0 = torch.randn(2, 3), rand_rot(2)
    p, r = torch.randn(2, 6, 3), so3_exp(torch.randn(2, 6, 3))
    dp, dr = relative_chunk(p0, r0, p, r)
    p2, r2 = compose_chunk(p0, r0, dp, dr)
    assert torch.allclose(p2, p, atol=1e-5) and torch.allclose(r2, r, atol=1e-4)


def test_min_jerk_profile():
    s = torch.linspace(0, 1, 11)
    m = min_jerk(s)
    assert m[0] == 0 and abs(float(m[-1]) - 1) < 1e-6 and (m[1:] >= m[:-1]).all()


def test_kinematic_path_reaches_goal():
    p0, r0 = torch.zeros(2, 3), rand_rot(2)
    pg, rg = torch.ones(2, 3), rand_rot(2)
    p, r = kinematic_path(p0, r0, pg, rg, 10)
    assert torch.allclose(p[:, -1], pg, atol=1e-5)
    assert geodesic_angle(r[:, -1], rg).max() < 1e-3


def test_kinematic_prior_composes_to_goal_and_respects_step_limit():
    p0, r0 = torch.zeros(1, 3), rand_rot(1)
    pg, rg = torch.tensor([[0.05, 0.0, 0.0]]), rand_rot(1)
    a = kinematic_prior(p0, r0, pg, rg, 10, grip=torch.ones(1))
    p, r = compose_chunk(p0, r0, a[..., :3], a[..., 3:9])
    assert torch.allclose(p[:, -1], pg, atol=1e-5) and (a[..., 9] == 1).all()
    lim = kinematic_prior(p0, r0, pg, rg, 10, max_step=0.004)
    assert lim[..., :3].norm(dim=-1).max() <= 0.004 + 1e-7


def test_euler_is_exact_for_constant_velocity():
    src, goal = torch.zeros(2, 4, 3), torch.randn(2, 4, 3)
    out = euler_sample(lambda x, e, i: goal - src, src, 5, torch.full((2,), POSITIVE))
    assert torch.allclose(out, goal, atol=1e-5)


def test_cfg_combines_conditional_and_unconditional():
    f = lambda x, e, i: torch.where((i == NULL)[:, None, None], torch.zeros_like(x), torch.ones_like(x))
    x = torch.zeros(2, 3, 1)
    v = guided(f, x, torch.zeros(2), torch.full((2,), POSITIVE), 2.0)
    assert torch.allclose(v, torch.full_like(x, 2.0))


def test_dct_tokenizer_roundtrip():
    tok = DCTActionTokenizer(16, 3, n_coef=16, scale=30)
    t = torch.linspace(0, 1, 16)
    a = torch.stack([t.sin(), t.cos(), t], -1)[None]
    assert (tok.decode(tok.encode(a)) - a).abs().max() < 0.05
    assert tok.encode(a).max() < tok.vocab_size


def test_two_hot_expectation_and_value_loss():
    head = DistributionalValueHead(4, 201)
    v = torch.tensor([-0.3, -0.71, 0.0, -1.0])
    th = two_hot(v, 201)
    assert torch.allclose(th.sum(-1), torch.ones(4))
    logits = torch.log(th.clamp_min(1e-12))
    assert torch.allclose(head.expectation(logits), v, atol=1e-4)


def test_nstep_advantage_matches_loop():
    r, v, n = torch.randn(12), torch.randn(12), 4
    ref = []
    for t in range(12):
        end = min(t + n, 12)
        boot = v[end] if end < 12 else 0.0
        ref.append(r[t:end].sum() + boot - v[t])
    assert torch.allclose(nstep_advantage(r, v, n), torch.stack(ref), atol=1e-5)


def test_recap_indicators_threshold_and_force_interventions():
    eps = [Episode(0, 20, True), Episode(0, 30, False, intervention=torch.arange(30) >= 25), Episode(1, 10, True)]
    cfg = RecapConfig(n_step=5, top_fraction=0.3)
    rewards, returns = episode_targets(eps, cfg)
    assert all(((x >= -1) & (x <= 0)).all() for x in returns)
    assert returns[0][0] > returns[1][0]
    vals = [torch.zeros_like(r) for r in rewards]
    adv = advantages(rewards, vals, cfg.n_step)
    ind, thr = indicators(eps, adv, cfg)
    assert set(thr) == {0, 1}
    assert (ind[1][25:] == POSITIVE).all()
    pos = torch.cat([i[: len(i)] for i in ind[:2]]) == POSITIVE
    assert 0.2 <= pos.float().mean() <= 0.6


def test_value_model_trains():
    b = make_batch()
    b["return"] = torch.tensor([-0.1, -0.5, -0.9])
    vm = ValueModel(TinyBackbone(width=32, vocab=128, state_dim=8, layers=1, heads=4), 21)
    opt = torch.optim.Adam(vm.parameters(), 3e-3)
    first = None
    for _ in range(60):
        loss, _ = vm(b)
        first = first or float(loss.detach())
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < first
    assert (vm.value(b) - b["return"]).abs().max() < 0.2


def test_forward_loss_and_knowledge_insulation():
    m = make_model()
    loss, logs = m(make_batch())
    assert torch.isfinite(loss) and {"flow", "fast", "target_nll", "mode"} <= set(logs)
    m.zero_grad()
    m.config.fast_aux = False
    m.config.w_target = m.config.w_mode = 0.0
    loss, _ = m(make_batch())
    loss.backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.expert.parameters())


def test_fast_aux_trains_backbone():
    m = make_model(w_target=0.0, w_mode=0.0)
    loss, _ = m(make_batch())
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.backbone.parameters())


def test_insulation_off_trains_backbone_from_flow():
    m = make_model(knowledge_insulation=False, fast_aux=False, w_target=0.0, w_mode=0.0)
    m(make_batch())[0].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.backbone.parameters())


def test_sample_shapes_and_prior_source():
    m = make_model().eval()
    out = m.sample(make_batch(), steps=3, beta=1.5)
    assert out["actions"].shape == (3, H, A) and torch.isfinite(out["actions"]).all()
    assert out["mode_probs"].shape == (3, 6)


def test_confident_prior_with_zero_expert_returns_prior():
    m = make_model().eval()
    for p in m.expert.action_out.parameters():
        torch.nn.init.zeros_(p)
    m.config.prior_tolerance = 1e9
    m.config.prior_min_scale = 0.0
    b = make_batch()
    out = m.sample(b, steps=2)
    p_goal = b["eef_pos"] + out["target_dpos"]
    r_goal = b["eef_rot"] @ rot6d_to_matrix(out["target_rot6d"])
    ref = kinematic_prior(b["eef_pos"], b["eef_rot"], p_goal, r_goal, H, b["gripper"])
    assert torch.allclose(out["actions"], ref, atol=1e-5)


def test_overfit_one_batch():
    torch.manual_seed(1)
    m = make_model(indicator_dropout=0.0, prior_dropout=0.0)
    b = make_batch(b=2)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    start = float(m(b)[0])
    for _ in range(150):
        loss, _ = m(b)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < 0.5 * start


def test_safety_filter_step_box_and_keep_out():
    p0 = torch.zeros(1, 3)
    p = torch.linspace(0, 1, 5)[None, :, None].expand(1, 5, 3).clone()
    r = torch.eye(3).expand(1, 5, 3, 3)
    lim = SafetyLimits(max_step=0.05, workspace_lo=(-1, -1, -1), workspace_hi=(0.1, 1, 1), keep_out=[((0.2, 0.2, 0.2), 0.05)])
    q, _, info = filter_chunk(p0, p, r, lim)
    steps = torch.cat([q[:, :1] - p0[:, None], q[:, 1:] - q[:, :-1]], 1).norm(dim=-1)
    assert steps.max() <= 0.05 + 1e-6 and q[..., 0].max() <= 0.1 + 1e-6
    assert info["position_edit"].max() > 0


def test_cbf_never_enters_sphere():
    c = torch.zeros(3)
    prev = torch.tensor([[0.3, 0.0, 0.0]])
    for _ in range(50):
        prev = cbf_sphere(prev, prev + torch.tensor([[-0.05, 0.001, 0.0]]), c, 0.1, 0.5)
        assert prev.norm() >= 0.1 - 1e-6


def test_cone_projection_bounds_tool_axis():
    r = so3_exp(torch.tensor([[1.2, 0.0, 0.0]]))
    tool, cone = torch.tensor([0.0, 0, 1]), torch.tensor([0.0, 0, 1])
    rp = cone_project(r, tool, cone, math.radians(30))
    ang = torch.acos((rp @ tool).squeeze(0) @ cone)
    assert ang <= math.radians(30) + 1e-4


def test_gripper_trigger_hysteresis_dwell_and_release_gate():
    g = GripperTrigger(0.6, 0.4, min_dwell=3)
    g.reset(torch.zeros(1))
    seq = [0.7, 0.3, 0.3, 0.3, 0.5, 0.3]
    out = [float(g(torch.tensor([x]))) for x in seq]
    assert out == [1, 1, 1, 0, 0, 0]
    g.reset(torch.ones(1))
    assert float(g(torch.tensor([0.1]), release_allowed=torch.tensor([False]))) == 1


def test_execute_steps_debounce():
    probs = torch.tensor([[0.45, 0.55, 0, 0, 0, 0]])
    mode, steps = execute_steps(probs, previous=torch.tensor([0]))
    assert int(mode) == 0 and int(steps) == 20
    mode, _ = execute_steps(probs)
    assert int(mode) == 1


def test_self_labels():
    t = 40
    pos = torch.zeros(t, 3)
    pos[:15, 0] = torch.linspace(0, 0.1, 15)
    pos[15:, 0] = 0.1
    pos[25:, 2] = torch.linspace(0, 0.1, 15)
    rot = torch.eye(3).expand(t, 3, 3)
    grip = torch.zeros(t)
    grip[18:] = 1
    tp, tr, idx = self_targets(pos, rot, grip, horizon=50)
    assert int(idx[0]) == 18 and int(idx[30]) == t - 1
    modes = self_modes(pos, grip)
    assert modes.shape == (t,) and int(modes[18]) == 1
