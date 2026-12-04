from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from surgicalvla.evaluation.export import latex_table, write_csv, write_json  # noqa: E402
from surgicalvla.evaluation.stats import bootstrap_ci, success_summary, summarize  # noqa: E402
from surgicalvla.evaluation.suites import libero_plus_axis, load_classification, vlabench_track  # noqa: E402
from surgicalvla.evaluation.taxonomy import taxonomy_counts  # noqa: E402

TRAJ_KEYS = ("msj", "dimensionless_jerk", "sparc", "path_length_m", "straightness", "rot_path_deg", "action_jitter",
             "obv_step_rate", "obv_max_deg")
EXTRA_METRICS = ("intention_score", "progress_score", "intention", "progress")


def _metrics(task: dict) -> dict:
    m = task.get("metrics") or {}
    return m if isinstance(m, dict) else ast.literal_eval(m)


def load_seed(seed_dir: Path) -> dict:
    info = json.loads((seed_dir / "eval_info.json").read_text())
    names = {}
    tf = seed_dir / "task_descriptions.json"
    if tf.exists():
        names = json.loads(tf.read_text())
    tasks = []
    for t in info["per_task"]:
        m = _metrics(t)
        key = f"{t['task_group']}_{t['task_id']}"
        extra = {k: [float(v) for v in m[k]] for k in m if any(e in k for e in EXTRA_METRICS) and isinstance(m[k], list)}
        tasks.append({"group": t["task_group"], "task_id": str(t["task_id"]), "key": key, "name": names.get(key, key),
                      "successes": [bool(s) for s in m.get("successes", [])], **extra})
    eps = []
    lat = []
    tj = seed_dir / "trajectories" / "episodes.jsonl"
    if tj.exists():
        for line in tj.read_text().splitlines():
            r = json.loads(line)
            (lat if r.get("type") == "latency" else eps).append(r)
    inst = seed_dir / "instrument" / "metrics.jsonl"
    det = []
    if inst.exists():
        for line in inst.read_text().splitlines():
            det += [e.get("detect_rate") for e in json.loads(line).get("episodes", [])]
    for e, d in zip(eps, det):
        e["detect_rate"] = d
    gov = seed_dir / "governor.json"
    return {"tasks": tasks, "episodes": eps, "latency": lat, "governor": json.loads(gov.read_text()) if gov.exists() else None}


def load_run(run_dir: Path) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for info in sorted(run_dir.rglob("eval_info.json")):
        seed_dir = info.parent
        out[seed_dir.parent.name][seed_dir.name] = load_seed(seed_dir)
    return out


def suite_row(run: str, suite: str, seeds: dict[str, dict], max_steps: int, lang_mode: str) -> tuple[dict, list[dict]]:
    per_seed = [[s for t in sd["tasks"] for s in t["successes"]] for sd in seeds.values()]
    flat = [s for g in per_seed for s in g]
    summ = success_summary(flat, per_seed)
    by_task: dict[str, list[bool]] = defaultdict(list)
    names = {}
    for sd in seeds.values():
        for t in sd["tasks"]:
            by_task[t["key"]] += t["successes"]
            names[t["key"]] = t["name"]
    lo, hi = bootstrap_ci([np.asarray(v, float) for v in by_task.values()], n_boot=2000)
    row = {"run": run, "suite": suite, "n": summ["n"], "sr": summ["sr"], "sr_wilson_lo": summ["wilson95"][0],
           "sr_wilson_hi": summ["wilson95"][1], "sr_task_boot_lo": 100 * lo, "sr_task_boot_hi": 100 * hi}
    if "seed_summary" in summ:
        ss = summ["seed_summary"]
        row.update({"sr_seed_mean": ss["mean"], "sr_seed_std": ss["std"], "sr_seed_ci_lo": ss["ci95"][0],
                    "sr_seed_ci_hi": ss["ci95"][1], "seeds": len(per_seed)})
    eps = [e for sd in seeds.values() for e in sd["episodes"]]
    if eps:
        for k in TRAJ_KEYS:
            s = summarize([e.get(k) for e in eps if isinstance(e.get(k), (int, float))])
            row[f"{k}_mean"], row[f"{k}_std"] = s["mean"], s["std"]
        succ = [e for e in eps if e.get("success")]
        row["ttc_steps_mean"] = summarize([e["length"] for e in succ])["mean"]
        row["ttc_s_mean"] = summarize([e["time_s"] for e in succ])["mean"]
        if any("obv_episode" in e for e in eps):
            row["obvr_episode_pct"] = 100 * float(np.mean([bool(e.get("obv_episode")) for e in eps]))
        halting = [e for e in eps if "premature_halt" in e]
        if halting:
            row["phr_pct"] = 100 * float(np.mean([e["premature_halt"] and not e["success"] for e in halting]))
            post = [e for e in halting if e.get("post_success_steps", 0) > 0]
            row["fcr_pct"] = 100 * float(np.mean([e["false_continuation"] for e in post])) if post else None
        row.update({f"fail/{k}": v for k, v in taxonomy_counts(eps, max_steps, lang_mode).items()})
        row["deadlock_pct"] = 100 * float(np.mean([bool(e.get("deadlock")) for e in eps]))
    lat = [l for sd in seeds.values() for l in sd["latency"] if l.get("step_ms_mean") is not None]
    if lat:
        row["step_ms_mean"] = float(np.mean([l["step_ms_mean"] for l in lat]))
        row["step_ms_p95"] = float(np.mean([l["step_ms_p95"] for l in lat]))
        row["step_ms_p99"] = float(np.mean([l["step_ms_p99"] for l in lat]))
        row["control_hz"] = 1000.0 / row["step_ms_mean"]
    extra = defaultdict(list)
    for sd in seeds.values():
        for t in sd["tasks"]:
            for k, v in t.items():
                if any(e in k for e in EXTRA_METRICS) and isinstance(v, list):
                    extra[k] += v
    for k, v in extra.items():
        row[f"{k}_mean"] = float(np.mean(v)) if v else None
    tasks = [{"run": run, "suite": suite, "task": names[k], "n": len(v), "sr": 100 * float(np.mean(v)) if v else None}
             for k, v in sorted(by_task.items())]
    return row, tasks


def libero_plus_rows(run: str, seeds: dict[str, dict], classification: dict | None, reference_sr: float | None) -> list[dict]:
    cells: dict[tuple[str, int | None], list[bool]] = defaultdict(list)
    for sd in seeds.values():
        for t in sd["tasks"]:
            cells[libero_plus_axis(t["name"], classification)] += t["successes"]
    rows = []
    for (axis, level), v in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        s = success_summary(v)
        rows.append({"run": run, "axis": axis, "level": level, "n": s["n"], "sr": s["sr"],
                     "delta_sr": None if reference_sr is None or s["sr"] is None else s["sr"] - reference_sr})
    return rows


def vlabench_rows(run: str, seeds: dict[str, dict], tracks: dict | None) -> list[dict]:
    cells: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for sd in seeds.values():
        for t in sd["tasks"]:
            tr = vlabench_track(t["name"], tracks)
            cells[tr]["successes"] += t["successes"]
            for k, v in t.items():
                if any(e in k for e in EXTRA_METRICS) and isinstance(v, list):
                    cells[tr][k] += v
    rows = []
    for tr, d in sorted(cells.items()):
        s = success_summary(d["successes"])
        r = {"run": run, "track": tr, "n": s["n"], "sr": s["sr"]}
        r.update({f"{k}_mean": float(np.mean(v)) for k, v in d.items() if k != "successes" and v})
        rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=dir; a name ending in @blank or @swap is a language ablation")
    ap.add_argument("--benchmark", default="libero", choices=["libero", "libero_plus", "vlabench"])
    ap.add_argument("--max-steps", type=int, default=220)
    ap.add_argument("--reference", default=None, help="run name whose unperturbed SR anchors ΔSR")
    ap.add_argument("--classification", default=None)
    ap.add_argument("--tracks", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    runs = {}
    for spec in a.runs:
        name, d = spec.split("=", 1)
        runs[name] = load_run(Path(d))
    rows, task_rows = [], []
    for name, suites in runs.items():
        mode = name.split("@", 1)[1] if "@" in name else "normal"
        for suite, seeds in sorted(suites.items()):
            r, t = suite_row(name, suite, seeds, a.max_steps, mode)
            rows.append(r)
            task_rows += t
    if a.benchmark == "libero":
        by_run = defaultdict(list)
        for r in rows:
            by_run[r["run"]].append(r["sr"])
        for run, v in by_run.items():
            if len(v) > 1:
                rows.append({"run": run, "suite": "average", "sr": float(np.mean(v))})
    lang = []
    base = {r["run"]: r["sr"] for r in rows if r.get("suite") != "average"}
    for name in runs:
        if "@" in name and name.split("@")[0] in base:
            ref = base[name.split("@")[0]]
            lang.append({"run": name.split("@")[0], "mode": name.split("@")[1], "sr": base[name], "sr_normal": ref,
                         "drop": ref - base[name]})
    extra = {}
    if a.benchmark == "libero_plus":
        cls = load_classification(a.classification)
        ref = base.get(a.reference) if a.reference else None
        extra["axes"] = [r for name, suites in runs.items() for seeds in suites.values() for r in libero_plus_rows(name, seeds, cls, ref)]
    if a.benchmark == "vlabench":
        tracks = json.loads(Path(a.tracks).read_text()) if a.tracks else None
        extra["tracks"] = [r for name, suites in runs.items() for seeds in suites.values() for r in vlabench_rows(name, seeds, tracks)]
    write_json({"benchmark": a.benchmark, "suites": rows, "tasks": task_rows, "language": lang, **extra}, out / "report.json")
    write_csv(rows, out / "suites.csv")
    write_csv(task_rows, out / "tasks.csv")
    if lang:
        write_csv(lang, out / "language.csv")
    for k, v in extra.items():
        write_csv(v, out / f"{k}.csv")
    cols = [("run", "Model"), ("suite", "Suite"), ("sr", "SR (\\%)"), ("sr_seed_std", "std"), ("sr_wilson_lo", "CI lo"),
            ("sr_wilson_hi", "CI hi"), ("n", "$N$")]
    tex = latex_table(rows, cols, "Success rate per suite (mean over seeds, Wilson 95\\% CI over episodes).", "tab:sr")
    traj_cols = [("run", "Model"), ("suite", "Suite"), ("msj_mean", "MSJ"), ("sparc_mean", "SPARC"),
                 ("path_length_m_mean", "Path (m)"), ("ttc_s_mean", "TTC (s)"), ("obvr_episode_pct", "OBVR (\\%)"),
                 ("obv_max_deg_mean", "Max viol. (deg)"), ("step_ms_p95", "p95 (ms)"), ("control_hz", "Hz")]
    tex += "\n" + latex_table(rows, traj_cols, "Trajectory quality, orientation safety and latency.", "tab:traj", 3)
    if lang:
        tex += "\n" + latex_table(lang, [("run", "Model"), ("mode", "Instruction"), ("sr_normal", "SR normal"),
                                         ("sr", "SR perturbed"), ("drop", "$\\Delta$")], "Language ablation.", "tab:lang")
    if extra.get("axes"):
        tex += "\n" + latex_table(extra["axes"], [("run", "Model"), ("axis", "Axis"), ("level", "Level"), ("sr", "SR"),
                                                  ("delta_sr", "$\\Delta$SR"), ("n", "$N$")], "LIBERO-Plus by axis and level.", "tab:lp")
    if extra.get("tracks"):
        tex += "\n" + latex_table(extra["tracks"], [("run", "Model"), ("track", "Track"), ("sr", "SR"), ("n", "$N$")],
                                  "VLABench by track.", "tab:vlab")
    (out / "tables.tex").write_text(tex)
    print(f"✓ report → {out} ({len(rows)} suite rows, {len(task_rows)} task rows)")


if __name__ == "__main__":
    main()
