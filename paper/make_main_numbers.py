"""Write paper/main_numbers.tex from saved evaluation results only (main.tex reads it).

    python3 paper/make_main_numbers.py

Every macro comes from an episodes.jsonl / summary.json under results/. A result that does not
exist yet prints as "--", so a missing evaluation is visible in the PDF instead of a number.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_arms import compare, load  # noqa: E402

R = ROOT / "results/libero/canonical"
SUITE = "libero_spatial"
RELEASED = R / "smolvla"
BASE = R / "smolvla_30k"
FULL = R / "full_30k"
PROBES = {"PZero": "obj_zero", "PShuf": "obj_shuffle", "PLat": "latent_drop", "PPlan": "planner_zero",
          "POri": "orient_zero", "PRand": "moe_random"}
DASH = "--"
# where the bowl starts in each LIBERO-Spatial task, as in fig_per_task.py
WHERE = {0: "between the plate and the ramekin", 1: "next to the ramekin", 2: "at the table centre",
         3: "on the cookie box", 4: "in the top drawer", 5: "on the ramekin", 6: "next to the cookie box",
         7: "on the stove", 8: "next to the plate", 9: "on the wooden cabinet"}
macros: dict[str, str] = {}


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def summary(root: Path) -> dict | None:
    f = root / "summary.json"
    return json.loads(f.read_text())["suites"][SUITE] if f.exists() else None


def success(name: str, root: Path, min_seeds: int = 1) -> None:
    s = summary(root)
    macros[name] = pct(s["success_mean"]) if s and len(s["seeds"]) >= min_seeds else DASH


def paired(prefix: str, a: Path, b: Path) -> dict | None:
    keys = [prefix + k for k in ("D", "DLo", "DHi", "P", "N")]
    try:
        r = compare(load(a), load(b))[SUITE]
    except (FileNotFoundError, KeyError):
        macros.update({k: DASH for k in keys})
        return None
    lo, hi = r["ci95_cluster_bootstrap"]
    macros.update({keys[0]: f"{100 * r['diff_b_minus_a']:+.1f}", keys[1]: f"{100 * lo:+.1f}", keys[2]: f"{100 * hi:+.1f}",
                   keys[3]: f"{r['mcnemar_p']:.2g}", keys[4]: f"{r['episodes']:,}"})
    return {"d": 100 * r["diff_b_minus_a"], "lo": 100 * lo, "hi": 100 * hi, "p": r["mcnemar_p"]}


# Decision rules stated in the hypotheses paragraph of main.tex, applied mechanically. None -> "--".
def effect(r: dict | None) -> str | None:
    """Direction of a paired difference: its 95% interval below zero, above zero, or across it."""
    if r is None:
        return None
    return "lower" if r["hi"] < 0 else "higher" if r["lo"] > 0 else "unclear"


def verdict(name: str, v: str | None) -> None:
    macros[name] = v if v else DASH


# released SmolVLA, canonical simulator: success and where its failures fall
success("nRelSucc", RELEASED)
success("nRelSuccThree", RELEASED, min_seeds=3)
eps = [json.loads(line) for line in (RELEASED / "episodes.jsonl").read_text().splitlines()] if (RELEASED / "episodes.jsonl").exists() else []
fails = Counter(e["task"] for e in eps if not e["success"])
macros["nRelFail"] = str(sum(fails.values())) if eps else DASH
macros["nRelTopFour"] = str(sum(n for _, n in fails.most_common(4))) if eps else DASH

# primary comparison: the released checkpoint against the full model; the retrained SmolVLA is a control
success("nBaseSucc", BASE, min_seeds=3)
success("nFullSucc", FULL, min_seeds=3)
h1 = paired("nRelVsFull", RELEASED, FULL)
paired("nFull", BASE, FULL)
paired("nRelVsBase", RELEASED, BASE)
cfg = sorted(Path.home().glob(".cache/huggingface/hub/models--lerobot--smolvla_libero/snapshots/*/train_config.json"))
if cfg:
    c = json.loads(cfg[-1].read_text())
    macros.update({"nRelSteps": f"{c['steps']:,}", "nRelBatch": str(c["batch_size"]), "vRelData": c["dataset"]["repo_id"]})
else:
    macros.update({"nRelSteps": DASH, "nRelBatch": DASH, "vRelData": DASH})

# probes on the full model
pr = {}
for p, d in PROBES.items():
    success(f"n{p}S", R / "probes" / d)
    pr[p] = paired(f"n{p}", FULL, R / "probes" / d)
shuf_vs_zero = paired("nShufVsZero", R / "probes/obj_zero", R / "probes/obj_shuffle")

# earlier configuration (objects, latent reasoning, routed expert; no planner, no orientation), 25k steps,
# evaluated in the local simulator at 256 px with seeds 1000 and 2000: probes are paired within that model only
V1 = ROOT / "results/libero/spatial_full25k_eval"
success("nVoneSucc", V1 / "full")
success("nRelLocalSucc", ROOT / "results/baselines/smolvla_libero")  # released checkpoint, local simulator
m = V1 / "full/metrics_summary.json"
macros["nPercMs"] = f"{json.loads(m.read_text())['latency']['perception_ms_per_env']:.0f}" if m.exists() else DASH
for p, d in {"Zero": "obj_zero", "Shuf": "obj_shuffle", "Lat": "latent_drop", "Rand": "moe_random",
             "Shared": "moe_shared"}.items():
    success(f"nVone{p}S", V1 / d)
    paired(f"nVone{p}", V1 / "full", V1 / d)

# iteration-1 screens on fresh layouts (results/horizon_sweep) and the gradient-importance probe
def sweep(name: str) -> dict:
    f = ROOT / "results/horizon_sweep" / name / "selection.json"
    return json.loads(f.read_text())["rates"] if f.exists() else {}


s1, s2, s4 = sweep("full"), sweep("full_s7002"), sweep("h004_steps20_s7002")
for key, src, h in (("nScrAten", s1, "10"), ("nScrAfifty", s1, "50"), ("nScrBten", s2, "10"), ("nScrBfifty", s2, "50"),
                    ("nScrStepsTwenty", s4, "10")):
    macros[key] = pct(src[h]) if h in src else DASH
if all(h in d for d in (s1, s2) for h in ("10", "50")):
    macros["nScrPoolTen"] = pct((s1["10"] + s2["10"]) / 2)
    macros["nScrPoolFifty"] = pct((s1["50"] + s2["50"]) / 2)
else:
    macros.update({"nScrPoolTen": DASH, "nScrPoolFifty": DASH})
imp = ROOT / "analysis/iter01/importance_groups.json"
if imp.exists():
    gi = json.loads(imp.read_text())
    text = [k for k in gi["ranked"] if k.startswith("vlm.text.L")][:4]
    macros["vImpTopText"] = ", ".join(str(int(k[-2:])) for k in sorted(text))
    def mean_pp(prefix):
        ks = [k for k in gi["groups"] if k.startswith(prefix)]
        return sum(gi["groups"][k]["taylor"] for k in ks) / max(sum(gi["groups"][k]["numel"] for k in ks), 1)
    macros["nImpVisOverFfn"] = f"{mean_pp('vlm.vision.L') / ((sum(gi['groups'][k]['taylor'] for k in gi['groups'] if '.moe.' in k or k.endswith('mlp_shared'))) / max(sum(gi['groups'][k]['numel'] for k in gi['groups'] if '.moe.' in k or k.endswith('mlp_shared')), 1)):.0f}"
    macros["nImpSteps"] = str(gi["steps"])
else:
    macros.update({"vImpTopText": DASH, "nImpVisOverFfn": DASH, "nImpSteps": DASH})

# H1: interval above zero and p < 0.05; refuted by the mirror image
verdict("vHOne", None if h1 is None else "supported" if h1["lo"] > 0 and h1["p"] < 0.05
        else "refuted" if h1["hi"] < 0 and h1["p"] < 0.05 else "inconclusive")
# H2: zeroing lowers success, and permuting costs less than zeroing (paired shuffle - zero above zero)
z = effect(pr["PZero"])
verdict("vHTwo", None if z is None or shuf_vs_zero is None else "supported" if z == "lower" and shuf_vs_zero["lo"] > 0
        else "partly supported" if z == "lower" else "refuted" if z == "higher" else "not supported")
# H3: removing the latent tokens and zeroing the planner context each lower success
e3 = [effect(pr["PLat"]), effect(pr["PPlan"])]
verdict("vHThree", None if None in e3 else "supported" if e3 == ["lower", "lower"]
        else "partly supported" if "lower" in e3 else "not supported")
# H4: random routing moves success by less than 3 points (interval inside (-3, 3))
r4 = pr["PRand"]
verdict("vHFour", None if r4 is None else "supported" if -3 < r4["lo"] and r4["hi"] < 3
        else "refuted" if r4["lo"] >= 3 or r4["hi"] <= -3 else "inconclusive")
# H5: orientation does no harm on symmetric objects: removing it does not raise success by 3 points or more
r5 = pr["POri"]
verdict("vHFive", None if r5 is None else "supported" if r5["hi"] < 3 else "refuted" if r5["lo"] >= 3 else "inconclusive")
for p in ("PZero", "PShuf", "PLat", "PPlan", "POri"):
    verdict(f"e{p}", {"lower": "lowered", "higher": "raised", "unclear": "did not measurably change"}.get(effect(pr[p])))

# per task over the paired episodes of the matched pair (feeds fig_per_task.py and the prose)
def outcomes(root: Path) -> dict[tuple, bool]:
    try:
        return {(e["seed"], e["task"], e["init_state"]): bool(e["success"]) for e in load(root) if e["suite"] == SUITE}
    except FileNotFoundError:
        return {}


ob, of = outcomes(RELEASED), outcomes(FULL)
keys = sorted(set(ob) & set(of))
if keys and h1 is not None:
    tasks = sorted({k[1] for k in keys}, key=lambda t: int(t.split(":")[-1]))
    rate = {name: {t: 100 * sum(o[k] for k in keys if k[1] == t) / sum(k[1] == t for k in keys) for t in tasks}
            for name, o in (("base", ob), ("full", of))}
    gains = [rate["full"][t] - rate["base"][t] for t in tasks]
    macros.update({"nTasks": str(len(tasks)), "nTasksUp": str(sum(g > 0 for g in gains)),
                   "nTasksDown": str(sum(g < 0 for g in gains))})
    order = sorted(range(len(tasks)), key=lambda i: gains[i])
    for tag, i in (("LossA", order[0]), ("LossB", order[1]), ("Gain", order[-1]), ("GainB", order[-2])):
        t = tasks[i]
        macros.update({f"nTask{tag}Base": f"{rate['base'][t]:.1f}", f"nTask{tag}Full": f"{rate['full'][t]:.1f}",
                       f"nTask{tag}Id": t.split(":")[-1], f"vTask{tag}": WHERE[int(t.split(":")[-1])]})
    (ROOT / "paper/per_task.json").write_text(json.dumps(rate, indent=1))
else:
    macros.update({"nTasksUp": DASH, "nTasksDown": DASH, "nTasks": DASH})

# training recipe of the matched pair, from the downloaded run_info.json; the two must agree
def recipe(name: str) -> tuple | None:
    f = ROOT / f"outputs/libero_spatial/{name}_30k/seed0/run_info.json"
    if not f.exists():
        return None
    c = json.loads(f.read_text())["config"]
    return (c["run"]["steps"], c["run"]["batch_size"] * c["run"].get("grad_accum", 1),
            bool(c["model"].get("train_expert_only", True)), bool(c["model"].get("freeze_vision_encoder", True)))


rf, rb = recipe("full"), recipe("smolvla")
if rf and rb and rf != rb:
    sys.exit(f"matched pair trained with different recipes: full {rf} vs smolvla {rb}")
if rf:
    steps, batch, expert_only, freeze_vis = rf
    macros["nSteps"] = f"{steps:,}"
    macros["nBatch"] = str(batch)
    macros["vBackbone"] = ("frozen" if expert_only and freeze_vis else "fine-tuned with the vision encoder frozen"
                           if freeze_vis else "fine-tuned end to end")
else:
    macros.update({"nSteps": DASH, "nBatch": DASH, "vBackbone": DASH})

# matched horizon study, canonical simulator, seeds 1000/2000/3000; the 25k model is the earlier configuration
EVO = R / "evo"
HOR = {"FullTen": EVO / "full_25k_h10", "FullFifty": EVO / "full_25k_h50", "RelTen": EVO / "smolvla_released_h10",
       "BaseTen": EVO / "smolvla_30k_h10", "RelFifty": RELEASED, "BaseFifty": BASE, "Final": FULL,
       "FinalTen": EVO / "full_30k_h10"}
for tag, d in HOR.items():
    success(f"nHor{tag}Succ", d, min_seeds=3)
for a, b in (("RelTen", "FullTen"), ("BaseTen", "FullTen"), ("RelFifty", "FullFifty"), ("BaseFifty", "FullFifty"),
             ("RelFifty", "RelTen"), ("BaseFifty", "BaseTen"), ("FullFifty", "FullTen"), ("Final", "FullFifty"),
             ("RelTen", "FinalTen"), ("BaseTen", "FinalTen"), ("Final", "FinalTen")):
    e = effect(paired(f"nHor{a}Vs{b}", HOR[a], HOR[b]))
    macros[f"eHor{a}Vs{b}"] = {"higher": "higher than", "lower": "lower than",
                               "unclear": "not separable from"}.get(e, DASH)
for tag, d in (("FullTen", "full_25k_h10"), ("RelTen", "smolvla_released_h10"), ("BaseTen", "smolvla_30k_h10"),
               ("FullFifty", "full_25k_h50"), ("FinalTen", "full_30k_h10")):
    seeds = sorted((EVO / d / SUITE).glob("seed*/eval_info.json"))
    macros[f"nHor{tag}Seeds"] = str(len(seeds))
    macros[f"nHor{tag}Partial"] = (pct(sum(json.loads(f.read_text())["overall"]["pc_success"] for f in seeds)
                                       / len(seeds) / 100) if seeds else DASH)

macros["vStatHor"] = "verified" if all(macros[f"nHor{t}Succ"] != DASH for t in ("FullTen", "RelTen", "BaseTen")) else "running"
macros["vStatEarly"] = "verified" if macros["nHorFullFiftySucc"] != DASH else "running"

# published SmolVLA numbers, checked against the paper and recorded in references/verified.json
ref = json.loads((ROOT / "references/verified.json").read_text()).get("R1", {}).get("libero_table2")
macros.update({"nPubSmolSpatial": str(ref["SmolVLA_0.45B"]["Spatial"]), "nPubSmolAvg": str(ref["SmolVLA_0.45B"]["Avg"]),
               "nPubPiSpatial": str(ref["pi0_3.3B"]["Spatial"])} if ref else
              {"nPubSmolSpatial": DASH, "nPubSmolAvg": DASH, "nPubPiSpatial": DASH})

# precision audit of the weights the unfreeze screens trained (tools/precision_audit.py)
pa = ROOT / "analysis/precision_audit.json"
if pa.exists():
    g = json.loads(pa.read_text())["groups"]
    macros.update({"nBfDecFrac": f"{100 * g['decoder_l0_3']['lost_at_2e-05']:.1f}",
                   "nBfSigFrac": f"{100 * g['siglip_l3_6']['lost_at_2e-05']:.1f}",
                   "nBfExpFracPeak": f"{100 * g['expert']['lost_at_0.0001']:.1f}"})
else:
    macros.update({"nBfDecFrac": DASH, "nBfSigFrac": DASH, "nBfExpFracPeak": DASH})

out = ROOT / "paper/main_numbers.tex"
out.write_text("% generated by paper/make_main_numbers.py from results/ -- do not edit\n"
               + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))
print(f"wrote {out}: {sum(v != DASH for v in macros.values())}/{len(macros)} values present")
