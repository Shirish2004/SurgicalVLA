import numpy as np
import torch
from torch import nn

from surgicalvla.modules.orientation import axis_angle_to_matrix, matrix_to_rotation_6d
from surgicalvla.modules.planner import ExpertFiLM, FuturePlanner, OrientationContext, StallMonitor
from surgicalvla.pseudolabels.demo_targets import DemoTargets, ProprioLayout

H = [5, 10, 25, 50]


def _demo(b=3):
    t = 120
    s = np.zeros((t, 8), np.float32)
    s[:, 0] = np.linspace(0, 1, t)
    s[:, 5] = np.linspace(0, 1, t)
    a = np.zeros((t, 7), np.float32)
    a[60:, 6] = 1
    dt = DemoTargets({0: (s, a)}, ProprioLayout((0, 3), (3, 6), "axis_angle", (6,)), H)
    return dt.for_batch(torch.zeros(b, dtype=torch.long), torch.tensor([10, 50, 100][:b]))


def _planner(**kw):
    return FuturePlanner(vlm_dim=32, expert_dim=24, horizons=H, num_phases=4, mem_dim=7, orient_dim=6, width=32, heads=4, **kw)


def test_planner_predicts_feeds_back_and_trains():
    torch.manual_seed(0)
    p = _planner()
    prefix, pad = torch.randn(3, 9, 32), torch.ones(3, 9, dtype=torch.bool)
    pad[0, 5:] = False
    pred = p(prefix, pad, torch.zeros(3, 7), torch.randn(3, 6))
    fb = p.feedback(pred)
    assert fb.shape == (3, len(H) + 1, 24)
    losses = p.losses(pred, _demo(), anticipation=True, orientation=True, subgoal=True, indicators=True,
                      future_latent=torch.randn(3, 32), latent_horizon=10)
    assert {"antic_pos_loss", "antic_grip_loss", "antic_latent_loss", "orient_future_rot_loss", "subgoal_phase_loss",
            "ind_progress_loss", "ind_phase_loss"} <= set(losses)
    sum(losses.values()).backward()
    assert p.queries.grad is not None and torch.isfinite(p.queries.grad).all()
    assert p.memory_from(pred).shape == (3, 7)


def test_feedback_probes_and_stopgrad():
    p = _planner()
    pred = p(torch.randn(3, 9, 32), torch.ones(3, 9, dtype=torch.bool), torch.zeros(3, 7))
    assert not p.feedback(pred, ablation="zero").any()
    assert torch.equal(p.feedback(pred, ablation="shuffle"), p.feedback(pred).roll(1, 0))
    p.feedback(pred, stopgrad=True).sum().backward()
    assert p.antic[0].weight.grad is None


def test_orientation_context_unnormalises_the_state():
    ctx = OrientationContext([3, 6], "axis_angle", num_objects=2, orient_dim=11, use_objects=True, max_state_dim=8)
    mean, std = torch.arange(8.0) * 0.1, torch.full((8,), 2.0)
    ctx.set_state_stats(mean, std)
    raw = torch.randn(4, 8)
    o = ctx((raw - mean) / std, torch.ones(4, 2, 11), torch.tensor([[1, 0]] * 4, dtype=torch.bool))
    assert torch.allclose(o[:, :6], matrix_to_rotation_6d(axis_angle_to_matrix(raw[:, 3:6])), atol=1e-5)
    assert o.shape == (4, 6 + 22) and o[:, 17:].abs().sum() == 0


def test_film_is_identity_at_init_and_conditions_after_update():
    norm = nn.LayerNorm(8)
    film = ExpertFiLM(ctx_dim=5, hidden=8, norms=[norm], width=16)
    x = torch.randn(2, 3, 8)
    film.set_context(torch.randn(2, 5))
    assert torch.allclose(norm(x), nn.functional.layer_norm(x, (8,), norm.weight, norm.bias))
    nn.init.normal_(film.net[-1].weight)
    film.set_context(torch.randn(2, 5))
    assert not torch.allclose(norm(x), nn.functional.layer_norm(x, (8,), norm.weight, norm.bias))
    film.set_context(None)
    assert torch.allclose(norm(x), nn.functional.layer_norm(x, (8,), norm.weight, norm.bias))


def test_stall_monitor_flags_flat_progress():
    m = StallMonitor(min_gain=0.02, patience=2)
    flags = [m.update(torch.tensor([v, 0.1 * i])) for i, v in enumerate([0.1, 0.11, 0.11, 0.12])]
    assert flags[-1].tolist() == [1.0, 0.0]
