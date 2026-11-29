import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("horizon_sweep", ROOT / "scripts" / "horizon_sweep.py")
hs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hs)


def _args(**kw):
    base = dict(policy="p", revision="", name="t", suite="libero_spatial", horizons=[5, 50], seeds=[7001],
                n_episodes=10, batch_size=10, resolution=256, policy_arg=None, dry_run=True)
    return SimpleNamespace(**{**base, **kw})


def test_sweep_uses_fresh_layouts_and_sets_the_horizon():
    cmd = hs.eval_cmd(_args(), 10)
    assert "init_states=false" in cmd and "n_action_steps=10" in cmd


def test_protocol_seeds_are_refused():
    with pytest.raises(SystemExit):
        hs.run(_args(seeds=[1000]))


def test_selection_prefers_the_longer_horizon_on_ties(tmp_path, monkeypatch):
    assert hs.choose({5: 0.8, 10: 0.9, 20: 0.9, 50: 0.7}) == 20
    monkeypatch.setattr(hs, "ROOT", tmp_path)
    for h, succ in ((5, [True, False]), (50, [True, True])):
        d = tmp_path / "results" / "horizon_sweep" / "t" / f"n{h}" / "libero_spatial" / "seed7001"
        d.mkdir(parents=True)
        (d / "eval_info.json").write_text(json.dumps({"per_task": [{"metrics": {"successes": succ}}]}))
    assert hs.select(_args())["selected"] == 50
