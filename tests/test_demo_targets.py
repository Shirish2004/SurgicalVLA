import numpy as np
import pytest
import torch

from surgicalvla.pseudolabels.demo_targets import DemoTargets, ProprioLayout, load_trajectories, rot6d_np


def _episode(t=120):
    s = np.zeros((t, 8), np.float32)
    s[:, 0] = np.linspace(0, 1, t)
    s[:, 5] = np.linspace(0, 1.0, t)
    a = np.zeros((t, 7), np.float32)
    a[:, 6] = -1
    a[60:, 6] = 1
    return s, a


LAYOUT = ProprioLayout((0, 3), (3, 6), "axis_angle", (6,))


def test_future_and_subgoal_targets_come_from_the_trajectory():
    s, a = _episode()
    dt = DemoTargets({3: (s, a)}, LAYOUT, [5, 50], chunk=50)
    out = dt.frame_targets(3, 40)
    assert np.allclose(out["demo.future_pos"][0], s[45, :3] - s[40, :3], atol=1e-6)
    assert np.allclose(out["demo.future_rot6d"][1], rot6d_np(s[90, 3:6], "axis_angle"), atol=1e-5)
    assert out["demo.grip_event"].tolist() == [0.0, 1.0]
    assert out["demo.subgoal_complete"] == 1 and out["demo.time_to_subgoal"] == pytest.approx(20 / 50)
    assert out["demo.progress"] == pytest.approx(40 / 119)
    late = dt.frame_targets(3, 100)
    assert late["demo.horizon_valid"].tolist() == [1.0, 0.0]


def test_memory_is_the_state_one_chunk_earlier():
    s, a = _episode()
    dt = DemoTargets({0: (s, a)}, LAYOUT, [5], num_phases=4, chunk=50)
    assert not dt.frame_targets(0, 10)["demo.memory"].any()
    m = dt.frame_targets(0, 80)["demo.memory"]
    assert m[0] == pytest.approx(30 / 119) and m[-1] == 1


def test_no_rotation_layout_switches_orientation_targets_off():
    s, a = _episode()
    dt = DemoTargets({0: (s, a)}, ProprioLayout((0, 3), None, "none", (6,)), [5])
    out = dt.for_batch(torch.tensor([0, 9]), torch.tensor([3, 3]))
    assert out["demo.rot_valid"].sum() == 0 and out["demo.valid"].tolist() == [1.0, 0.0]


def test_trajectories_load_from_parquet_and_are_cached(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    (tmp_path / "data" / "chunk-000").mkdir(parents=True)
    s, a = _episode(10)
    rows = {"episode_index": [7] * 10, "frame_index": list(range(10))[::-1], "observation.state": s[::-1].tolist(),
            "action": a[::-1].tolist()}
    pq.write_table(pa.table(rows), tmp_path / "data" / "chunk-000" / "file-000.parquet")
    got = load_trajectories(tmp_path, tmp_path / "cache")
    assert np.allclose(got[7][0], s) and list((tmp_path / "cache").glob("demo-*.npz"))
    assert np.allclose(load_trajectories(tmp_path, tmp_path / "cache")[7][1], a)


def test_train_builds_demo_targets_only_for_the_planner(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from scripts.train import build_demo_targets
    from surgicalvla.modules.configuration_smolvla_moe import SmolVLAMoEConfig

    (tmp_path / "data").mkdir()
    s, a = _episode(20)
    pq.write_table(pa.table({"episode_index": [0] * 20, "frame_index": list(range(20)), "observation.state": s.tolist(),
                             "action": a.tolist()}), tmp_path / "data" / "f.parquet")
    cfg = {"aux": {"sidecar_root": str(tmp_path / "pl")}}
    assert build_demo_targets(cfg, SmolVLAMoEConfig(), "x/y", None, str(tmp_path)) is None
    conf = SmolVLAMoEConfig(anticipation=True, proprio_pos_slice=[0, 3], proprio_rot_slice=[3, 6], proprio_rot_format="axis_angle")
    dt = build_demo_targets(cfg, conf, "x/y", None, str(tmp_path))
    assert dt.has_rotation and dt.frame_targets(0, 0)["demo.valid"] == 1
