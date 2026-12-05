import math
import pytest

import numpy as np
import torch

from surgicalvla.evaluation.export import latex_table
from surgicalvla.evaluation.halting import halting_metrics, subgoal_prf
from surgicalvla.evaluation.recorder import perturb_tasks
from surgicalvla.evaluation.stats import summarize, wilson
from surgicalvla.evaluation.suites import libero_plus_axis
from surgicalvla.evaluation.taxonomy import classify
from surgicalvla.evaluation.trajectory import axis_angle_to_matrix, episode_metrics, geodesic_deg, mean_squared_jerk, sparc
from surgicalvla.modules.boundary import OrientationBoundary, tool_axis_angle
from surgicalvla.modules.termination import HaltController, TerminationHead, hold_chunk
from surgicalvla.training.augment import BatchImageAugment


def test_augment_keeps_shape_and_range():
    aug = BatchImageAugment(keys=["img"])
    x = torch.rand(4, 3, 32, 32)
    y = aug({"img": x.clone()})["img"]
    assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1
    assert not torch.allclose(x, y)


def test_augment_disabled_from_config():
    assert BatchImageAugment.from_config(None, ["a"]) is None
    assert BatchImageAugment.from_config({"enabled": False}, ["a"]) is None
    assert BatchImageAugment.from_config({"enabled": True, "crop_scale": 0.8}, ["a"]).keys == ["a"]


def test_termination_losses_and_halt():
    head = TerminationHead(16, 8, width=32, window=5, action_dim=7)
    out = head(torch.randn(3, 10, 16), torch.ones(3, 10, dtype=torch.bool), torch.randn(3, 8))
    demo = {"demo.valid": torch.ones(3), "demo.frames_left": torch.tensor([0.0, 3.0, 40.0]),
            "demo.progress": torch.tensor([1.0, 0.9, 0.1]), "demo.has_next": torch.tensor([0.0, 0.0, 1.0])}
    losses = head.losses(out, demo)
    assert set(losses) == {"term_progress_loss", "term_done_loss", "term_next_loss"}
    sum(losses.values()).backward()
    halt = HaltController(0.5, 2)
    assert not halt.update(torch.tensor([0.9, 0.1])).any()
    assert halt.update(torch.tensor([0.9, 0.1])).tolist() == [True, False]


def test_hold_chunk_zero_raw_delta_and_gripper_kept():
    mean, std = torch.tensor([0.1] * 6 + [0.0]), torch.tensor([0.5] * 6 + [1.0])
    chunk = torch.randn(2, 4, 7)
    held = hold_chunk(chunk, mean, std, [6])
    raw = held[..., :6] * std[:6] + mean[:6]
    assert torch.allclose(raw, torch.zeros_like(raw), atol=1e-6)
    assert torch.allclose(held[:, :, 6], chunk[:, :1, 6].expand(-1, 4))


def _boundary():
    b = OrientationBoundary(7, 8, [3, 6], "axis_angle", [3, 4, 5], rot_scale=0.5, margin_deg=0.0)
    rng = np.random.default_rng(0)
    traj = {}
    for e in range(4):
        st = np.zeros((50, 8), np.float32)
        st[:, 3:6] = np.array([math.pi, 0, 0]) + rng.normal(0, 0.05, (50, 3))
        traj[e] = (st, rng.normal(0, 0.1, (50, 7)).astype(np.float32))
    info = b.fit(traj, 0.99)
    return b, info


def test_boundary_fit_and_projection_reduces_violation():
    b, info = _boundary()
    assert 0 < info["cone_deg"] < 30
    state = torch.zeros(2, 8)
    state[:, 3] = math.pi
    acts = torch.zeros(2, 10, 7)
    acts[..., 3] = 0.5
    losses = b.loss(acts, state, torch.ones(2))
    assert float(losses["boundary_cone_loss"]) > 0 and float(losses["boundary_box_loss"]) > 0
    proj = b.project(acts, state)
    ang_before = tool_axis_angle(b.rollout(b.start_rotation(state), b.raw_actions(acts)), b.axis).max()
    ang_after = tool_axis_angle(b.rollout(b.start_rotation(state), b.raw_actions(proj)), b.axis).max()
    assert float(ang_after) <= float(b.cone) + 1e-4 < float(ang_before)


def test_sparc_and_jerk_rank_smooth_above_noisy():
    tau = np.linspace(0, 1, 41)
    x = 0.2 * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)
    smooth = np.stack([x, np.zeros_like(x), np.zeros_like(x)], -1)
    noisy = smooth + np.random.default_rng(0).normal(0, 0.003, smooth.shape)
    sp = lambda p: sparc(np.linalg.norm(np.diff(p, axis=0), axis=-1) * 20, 20.0)  # noqa: E731
    assert sp(smooth) > sp(noisy)
    assert mean_squared_jerk(smooth, 0.05) < mean_squared_jerk(noisy, 0.05)


def test_geodesic_and_episode_metrics():
    r = axis_angle_to_matrix(np.array([[0, 0, math.pi / 2], [0, 0, 0]]))
    assert abs(geodesic_deg(r[0], r[1]) - 90) < 1e-6
    st = np.zeros((30, 8))
    st[:, 0] = np.linspace(0, 0.3, 30)
    st[:, 3] = math.pi
    ep = episode_metrics(st, None, 30, True, 20.0, cone=(np.array([0, 0, -1.0]), 10.0))
    assert ep["obv_episode"] is False and abs(ep["path_length_m"] - 0.3) < 1e-9 and ep["straightness"] > 0.99


def test_stats_halting_taxonomy_suites_export():
    s = summarize([80, 82, 84])
    assert abs(s["mean"] - 82) < 1e-9 and s["ci95"][0] < 82 < s["ci95"][1]
    lo, hi = wilson(43, 50)
    assert lo < 0.86 < hi
    h = halting_metrics(np.array([0.1, 0.2, 0.95, 0.4, 0.97]), success_step=2, length=5, threshold=0.5)
    assert not h["premature_halt"] and h["false_continuation"]
    assert subgoal_prf(np.array([0.9, 0.1, 0.8]), np.array([1, 0, 0]))["precision"] == 0.5
    assert classify({"success": False, "deadlock": True, "length": 100}, 220) == "kinematic_deadlock"
    assert classify({"success": True}, 220, "swap") == "language_ignored"
    assert libero_plus_axis("pick_bowl_light_level3")[0] == "light"
    assert perturb_tasks(["a", "b", "a"], "swap") == {"a": "b", "b": "a"}
    assert "\\toprule" in latex_table([{"m": "x", "sr": 1.0}], [("m", "M"), ("sr", "SR")], "c", "l")


def test_governor_duty_tick_sleeps_proportionally():
    import time

    import pytest

    pytest.importorskip("pynvml")
    from surgicalvla.governor import GpuGovernor

    try:
        g = GpuGovernor(duty=0.8, quantum=0.01)
    except Exception:
        pytest.skip("no NVML device")
    g.close()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    g.streak = 0
    g._tick = time.perf_counter() - 0.04
    assert 0.009 < g.duty_tick() < 0.02
    g.streak = 2
    g._tick = time.perf_counter() - 0.04
    assert g.duty_tick() >= 1.5


def test_demo_memory_lag_follows_execution_horizon():
    from surgicalvla.pseudolabels.demo_targets import DemoTargets, ProprioLayout

    st = np.zeros((100, 8), np.float32)
    st[:, 0] = np.linspace(0, 1, 100)
    act = np.zeros((100, 7), np.float32)
    traj = {0: (st, act)}
    lay = ProprioLayout((0, 3), None, "none", (6,))
    old = DemoTargets(traj, lay, [10], chunk=50).frame_targets(0, 60)["demo.memory"][0]
    new = DemoTargets(traj, lay, [10], chunk=50, memory_lags=[10]).frame_targets(0, 60)["demo.memory"][0]
    assert abs(old - 10 / 99) < 1e-6 and abs(new - 50 / 99) < 1e-6


def test_boundary_gradient_finite_inside_cone():
    b, _ = _boundary()
    state = torch.zeros(2, 8)
    state[:, 3] = math.pi
    acts = torch.zeros(2, 10, 7, requires_grad=True)
    losses = b.loss(acts, state, torch.ones(2))
    (losses["boundary_cone_loss"] + losses["boundary_box_loss"]).backward()
    assert torch.isfinite(acts.grad).all()


def test_consensus_chunk_picks_medoid_on_executed_dims():
    from surgicalvla.modules.modeling_smolvla_moe import consensus_chunk

    base = torch.zeros(1, 5, 50, 32)
    base[0, 1, :, :7] = 0.1
    base[0, 2, :, :7] = 0.2
    base[0, 3, :, :7] = 5.0
    base[0, 4, :, :7] = -5.0
    base[0, :, :, 7:] = torch.randn(5, 50, 25) * 100
    out = consensus_chunk(base, 7, 10)
    assert torch.allclose(out[0, :, :7], torch.full((50, 7), 0.1))
    assert torch.equal(consensus_chunk(base[:, :1], 7, 10), base[:, 0])


def test_event_memory_written_only_on_phase_advance():
    from surgicalvla.modules.modeling_smolvla_moe import event_memory

    def m(p, prog):
        v = torch.zeros(1, 7)
        v[0, 0] = prog
        v[0, 1 + p] = 1
        v[0, 6] = 1
        return v

    mem, ph = event_memory(m(0, 0.1), None, None, 4)
    assert torch.equal(mem, torch.zeros(1, 7)) and int(ph) == 0
    mem, ph = event_memory(m(1, 0.3), mem, ph, 4)
    assert float(mem[0, 0]) == pytest.approx(0.3) and int(ph) == 1
    mem2, ph2 = event_memory(m(1, 0.5), mem, ph, 4)
    assert torch.equal(mem2, mem) and int(ph2) == 1
    mem3, _ = event_memory(m(0, 0.6), mem2, ph2, 4)
    assert torch.equal(mem3, mem)


def test_demo_event_memory_is_horizon_free():
    from surgicalvla.pseudolabels.demo_targets import DemoTargets, ProprioLayout

    st = np.zeros((100, 8), np.float32)
    st[:, 0] = np.linspace(0, 1, 100)
    act = np.zeros((100, 7), np.float32)
    act[40:, 6] = 1
    dt = DemoTargets({0: (st, act)}, ProprioLayout((0, 3), None, "none", (6,)), [10], chunk=50, memory_mode="event")
    d = dt._episode(0)
    first = int(d["keys"][0])
    assert dt.memory_frame(d, first - 1) == -1
    assert dt.memory_frame(d, first + 5) == first


def test_to_uint8_channels_last():
    from surgicalvla.evaluation.recorder import to_uint8

    x = torch.rand(2, 3, 8, 8)
    out = to_uint8(x)
    assert out.shape == (2, 8, 8, 3) and out.dtype == np.uint8
    assert to_uint8(np.zeros((2, 8, 8, 3), np.uint8)).shape == (2, 8, 8, 3)
