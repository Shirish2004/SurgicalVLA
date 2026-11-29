import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("eval_ablation_report", ROOT / "scripts" / "eval_ablation_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_instrument_fields_join_tasks_with_trailing_newline(tmp_path):
    mod = _module()
    seed = tmp_path / "libero_spatial" / "seed1000"
    (seed / "instrument").mkdir(parents=True)
    task = "pick up the bowl"
    info = {"per_task": [{"task_id": 0, "metrics": {"successes": [True, False]}}]}
    (seed / "eval_info.json").write_text(json.dumps(info))
    (seed / "task_descriptions.json").write_text(json.dumps({"libero_spatial_0": task}))
    rollout = {"type": "rollout", "task": task + "\n", "batch": 2,
               "episodes": [{"row": r, "detect_rate": 0.5 + r, "mean_targets": 3.0, "mean_top_score": 0.8,
                             "gripper_rate": 1.0} for r in range(2)]}
    (seed / "instrument" / "metrics.jsonl").write_text(json.dumps(rollout) + "\n")
    eps = mod.load_condition(tmp_path)
    assert [e["detect_rate"] for e in eps] == [0.5, 1.5]
