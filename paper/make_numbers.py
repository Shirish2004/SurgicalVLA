"""Every number in the paper, as LaTeX macros, computed from result files (never typed by hand).

    python3 paper/make_numbers.py            # writes paper/numbers.tex

A value whose source file does not exist yet is written as PENDING; check_submission.sh fails on it.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
EVAL = R / "libero/spatial_full25k_eval"
CANON = R / "libero/canonical"
OUT = Path(__file__).with_name("numbers.tex")
macros: dict[str, str] = {}


def put(name: str, value, fmt: str = "{:.1f}") -> None:
    macros[name] = "PENDING" if value is None else (fmt.format(value) if isinstance(value, (int, float)) else str(value))


def pct(x):
    return None if x is None else 100 * x


def episodes(path: Path, condition: str | None = None) -> list[dict]:
    rows = list(csv.DictReader(path.open())) if path.exists() else []
    return [r for r in rows if condition is None or r["condition"] == condition]


def seed_eps(root: Path) -> dict[tuple, bool]:
    """(seed, task_id, episode) -> success from eval_info.json files of one evaluation root."""
    out = {}
    for info in sorted(root.glob("libero_spatial/seed*/eval_info.json")):
        seed = int(info.parent.name.removeprefix("seed"))
        for t in json.loads(info.read_text())["per_task"]:
            for i, s in enumerate(t["metrics"]["successes"]):
                out[(seed, int(t["task_id"]), i)] = bool(s)
    return out


def cluster_ci(a: dict, b: dict | None = None, n_boot: int = 10000, seed: int = 0):
    keys = sorted(set(a) & set(b)) if b is not None else sorted(a)
    if not keys:
        return None
    clusters: dict[tuple, list[float]] = {}
    for k in keys:
        clusters.setdefault((k[1], k[2]), []).append(float(a[k]) - (float(b[k]) if b is not None else 0.0))
    vals = np.array([np.mean(v) for v in clusters.values()])
    rng = np.random.default_rng(seed)
    boots = vals[rng.integers(0, len(vals), (n_boot, len(vals)))].mean(1)
    mean = float(np.mean([float(a[k]) - (float(b[k]) if b is not None else 0.0) for k in keys]))
    return mean, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(keys)


def mcnemar(a: dict, b: dict) -> float:
    keys = set(a) & set(b)
    x = sum(a[k] and not b[k] for k in keys)
    y = sum(b[k] and not a[k] for k in keys)
    n = x + y
    if n == 0:
        return 1.0
    k = min(x, y)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def fmt_p(p: float) -> str:
    if p >= 0.01:
        return f"{p:.2f}"
    e = int(math.floor(math.log10(p)))
    return f"{p / 10**e:.1f}\\times10^{{{e}}}"


# ----------------------------------------------------------------------------- existing SFT results
comp = json.loads((EVAL / "comparison.json").read_text()) if (EVAL / "comparison.json").exists() else None
if comp:
    c, eff = comp["conditions"], comp["effects_vs_full"]
    put("FullSucc", pct(c["full"]["success"]))
    put("FullLo", pct(c["full"]["ci95"][0]))
    put("FullHi", pct(c["full"]["ci95"][1]))
    put("SmolLocalSucc", pct(c["smolvla"]["success"]))
    put("SmolLocalLo", pct(c["smolvla"]["ci95"][0]))
    put("SmolLocalHi", pct(c["smolvla"]["ci95"][1]))
    put("EvalSeeds", len(comp["seeds"]), "{:d}")
    names = {"obj_zero": "ObjZero", "obj_shuffle": "ObjShuffle", "moe_shared": "MoeShared", "moe_random": "MoeRandom",
             "latent_drop": "LatentDrop", "smolvla": "Smol"}
    for key, name in names.items():
        e = eff.get(key)
        if e:
            put(f"D{name}", pct(e["delta"]), "{:+.1f}")
            put(f"D{name}Lo", pct(e["ci95"][0]), "{:+.1f}")
            put(f"D{name}Hi", pct(e["ci95"][1]), "{:+.1f}")
            put(f"P{name}", fmt_p(e["p_mcnemar"]), "{}")
        if key in c:
            put(f"S{name}", pct(c[key]["success"]))
    usage = np.array(list(comp["expert_usage_full"]["per_task"].values()))
    mean_use = usage.mean(0)
    put("RouterEntropy", float(-(mean_use * np.log(mean_use)).sum() / np.log(len(mean_use))), "{:.3f}")
    put("ExpertShareSpread", float((usage.max(0) - usage.min(0)).max()), "{:.3f}")

full = episodes(EVAL / "all_episodes.csv", "full")
if full:
    fails = [r for r in full if r["success"] == "False"]
    put("NEpisodes", len(full), "{:d}")
    put("NFail", len(fails), "{:d}")
    put("NFailTimeout", sum(r["length"] == "280" for r in fails), "{:d}")
    top = Counter(r["task_id"] for r in fails).most_common(4)
    put("TopFourShare", 100 * sum(v for _, v in top) / len(fails))
    put("TopFourTasks", ", ".join(str(int(t) + 1) for t, _ in sorted(top, key=lambda x: int(x[0]))), "{}")
    lens = [int(r["length"]) for r in full if r["success"] == "True"]
    put("MedianSuccessLen", statistics.median(lens), "{:.0f}")
    put("ObsPerSuccess", statistics.median(lens) / 50, "{:.1f}")
    det = [float(r["detect_rate"]) for r in fails if r["detect_rate"]]
    put("DetectFail", 100 * float(np.mean(det)) if det else None)

# ----------------------------------------------------------------------------- canonical image
for name, cond in (("Smol", "smolvla"), ("Full", "full")):
    canon, local = seed_eps(CANON / cond), seed_eps(EVAL / cond if cond == "full" else R / "baselines/smolvla_libero")
    ci = cluster_ci(canon) if canon else None
    seeds = sorted({k[0] for k in canon})
    complete = len(seeds) >= 2
    put(f"Canon{name}Succ", pct(ci[0]) if ci and complete else None)
    put(f"Canon{name}Lo", pct(ci[1]) if ci and complete else None)
    put(f"Canon{name}Hi", pct(ci[2]) if ci and complete else None)
    d = cluster_ci(canon, local) if canon and local and complete else None
    put(f"Canon{name}VsLocal", pct(d[0]) if d else None, "{:+.1f}")
    seed1000 = {k: v for k, v in canon.items() if k[0] == 1000}
    put(f"Canon{name}SeedOne", pct(np.mean(list(seed1000.values()))) if len(seed1000) == 500 else None)
base_local = seed_eps(R / "baselines/smolvla_libero")
s1000 = {k: v for k, v in base_local.items() if k[0] == 1000}
put("SmolLocalSeedOne", pct(np.mean(list(s1000.values()))) if len(s1000) == 500 else None)
t5 = [v for k, v in s1000.items() if k[1] == 5]
put("SmolLocalTaskSix", pct(np.mean(t5)) if t5 else None, "{:.0f}")
cf, cs = seed_eps(CANON / "full"), seed_eps(CANON / "smolvla")
if len({k[0] for k in cf}) >= 2 and len({k[0] for k in cs}) >= 2:
    d = cluster_ci(cf, cs)
    put("CanonDelta", pct(d[0]), "{:+.1f}")
    put("CanonDeltaLo", pct(d[1]), "{:+.1f}")
    put("CanonDeltaHi", pct(d[2]), "{:+.1f}")
    put("CanonDeltaP", fmt_p(mcnemar(cf, cs)), "{}")
else:
    for k in ("CanonDelta", "CanonDeltaLo", "CanonDeltaHi", "CanonDeltaP"):
        put(k, None)

# ----------------------------------------------------------------------------- horizon sweep
sel = R / "horizon_sweep/full/selection.json"
if sel.exists():
    s = json.loads(sel.read_text())
    for h, r in s["rates"].items():
        put(f"Horizon{['', 'Five', 'Ten', 'Twenty', 'Fifty'][[0, 5, 10, 20, 50].index(int(h))]}", pct(r))
    put("HorizonSelected", int(s["selected"]), "{:d}")
    put("HorizonEpisodes", int(next(iter(s["episodes"].values()))), "{:d}")
else:
    for k in ("HorizonFive", "HorizonTen", "HorizonTwenty", "HorizonFifty", "HorizonSelected", "HorizonEpisodes"):
        put(k, None)

# ----------------------------------------------------------------------------- preliminary v2 arms
ARMS = {"full": "ArmFull", "anticipate": "ArmAnt", "subgoal": "ArmSub", "orient_both": "ArmOri", "full_dense_param_matched": "ArmDpm"}
arm_eps = {a: seed_eps(R / f"ablations/libero_spatial/{a}/seed0") for a in ARMS}
for a, name in ARMS.items():
    e = arm_eps[a]
    ok = len(e) == 1500
    put(f"{name}Succ", pct(np.mean(list(e.values()))) if ok else None)
    if a != "full":
        d = cluster_ci(e, arm_eps["full"]) if ok and len(arm_eps["full"]) == 1500 else None
        put(f"{name}D", pct(d[0]) if d else None, "{:+.1f}")
        put(f"{name}Lo", pct(d[1]) if d else None, "{:+.1f}")
        put(f"{name}Hi", pct(d[2]) if d else None, "{:+.1f}")
        put(f"{name}P", fmt_p(mcnemar(e, arm_eps["full"])) if d else None, "{}")

# ----------------------------------------------------------------------------- power and orientation math
if comp and "moe_random" in comp["effects_vs_full"]:
    e = comp["effects_vs_full"]["moe_random"]
    disc = (e["a_only_success"] + e["b_only_success"]) / e["n_pairs"]
    put("DiscordRate", 100 * disc)
    for n, name in ((1500, "MdeThree"), (1000, "MdeTwo")):
        put(name, 100 * (1.96 + 0.84) * math.sqrt(disc / n))
pilot = R / "orientation/estimator_pilot.json"
if pilot.exists():
    o = json.loads(pilot.read_text())
    put("OriFrames", o["frames"], "{:d}")
    put("OriAligned", 100 * o["aligned_fraction"])
    put("OriBowlConf", o["target_conf_mean"], "{:.2f}")
    put("OriBowlConfHi", o["target_conf_p90"], "{:.2f}")
    put("OriBowlEtwo", o["target_e2_mean"], "{:.2f}")
    put("OriGripConf", o["gripper_conf_mean"], "{:.2f}")
    put("OriTilt", math.degrees(math.asin(math.sqrt(o["target_e2_mean"]))), "{:.0f}")
    put("OriDiscW", o["target_e2_mean"] ** 2, "{:.2f}")
    put("OriSecPerFrame", o["seconds_per_frame_shared_gpu"], "{:.2f}")
for r in (4, 8):
    put(f"BarW{'Four' if r == 4 else 'Eight'}", (1 - 1 / r**2) ** 2, "{:.2f}")

# ----------------------------------------------------------------------------- cost (smoke)
smoke = R / "smoke/v2_modules.json"
if smoke.exists():
    rows = {r.get("component"): r for r in json.loads(smoke.read_text()) if "component" in r}
    fv2 = rows.get("full_v2", {})
    put("PlannerParams", fv2.get("planner_params_m"))
    put("FilmParams", fv2.get("film_params_m"))
    put("PlannerGflops", fv2.get("planner_gflops_per_sample"), "{:.1f}")
    put("BaseParams", rows.get("base", {}).get("params_m"), "{:.0f}")
    pc = [r for r in json.loads(smoke.read_text()) if "perception_ms" in r]
    put("PerceptionMs", pc[0]["perception_ms"] if pc else None, "{:.0f}")

lines = ["% generated by paper/make_numbers.py; do not edit"]
lines += [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in sorted(macros.items())]
OUT.write_text("\n".join(lines) + "\n")
pending = [k for k, v in macros.items() if v == "PENDING"]
print(f"{len(macros)} macros -> {OUT}; pending: {', '.join(pending) or 'none'}")
