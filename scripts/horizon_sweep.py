"""Execution-horizon sweep on fresh random layouts (never on the benchmark init states).

    pixi run -e dev python scripts/horizon_sweep.py run --policy <ckpt> --name full
    pixi run -e dev python scripts/horizon_sweep.py select --name full

``run`` evaluates ``n_action_steps`` in ``--horizons`` with ``init_states=false`` and seeds
disjoint from the protocol seeds, so the layouts differ from the 50 benchmark init states.
``select`` picks the horizon with the highest success (ties: the longer horizon, it costs fewer
replans) and writes ``selection.json``; the protocol number stays the 50-step evaluation.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_SEEDS = {1000, 2000, 3000}
DEFAULT_SEEDS = [7001]


def eval_cmd(args, horizon: int) -> list[str]:
    out = ROOT / "results" / "horizon_sweep" / args.name / f"n{horizon}"
    cmd = [sys.executable, str(ROOT / "scripts" / "eval_libero_baseline.py"), "run", "--policy", args.policy,
           "--revision", args.revision, "--suites", args.suite, "--seeds", *map(str, args.seeds),
           "--n-episodes", str(args.n_episodes), "--batch-size", str(args.batch_size),
           "--resolution", str(args.resolution), "--out", str(out),
           "--env-arg", "init_states=false", "--policy-arg", f"n_action_steps={horizon}"]
    for kv in args.policy_arg or []:
        cmd += ["--policy-arg", kv]
    return cmd


def run(args) -> None:
    if PROTOCOL_SEEDS & set(args.seeds):
        sys.exit(f"seeds {sorted(PROTOCOL_SEEDS & set(args.seeds))} are protocol seeds; use disjoint ones")
    for h in args.horizons:
        cmd = eval_cmd(args, h)
        print("[run]", " ".join(cmd), flush=True)
        if not args.dry_run and subprocess.call(cmd) != 0:
            sys.exit(f"horizon {h} failed")
    if not args.dry_run:
        select(args)


def success_rate(run_dir: Path) -> tuple[float, int] | None:
    hits = n = 0
    for info in run_dir.glob("*/seed*/eval_info.json"):
        for task in json.loads(info.read_text()).get("per_task", []):
            s = task["metrics"]["successes"]
            hits += sum(bool(x) for x in s)
            n += len(s)
    return (hits / n, n) if n else None


def choose(rates: dict[int, float]) -> int:
    best = max(rates.values())
    return max(h for h, r in rates.items() if r == best)


def select(args) -> dict:
    base = ROOT / "results" / "horizon_sweep" / args.name
    rates, counts = {}, {}
    for d in sorted(base.glob("n*")):
        got = success_rate(d)
        if got:
            rates[int(d.name[1:])], counts[int(d.name[1:])] = got
    if not rates:
        sys.exit(f"no finished horizons under {base}")
    out = {"rates": rates, "episodes": counts, "selected": choose(rates), "layouts": "init_states=false",
           "rule": "highest success on fresh layouts; ties -> longer horizon"}
    (base / "selection.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--policy", required=True)
    r.add_argument("--revision", default="")
    r.add_argument("--name", required=True)
    r.add_argument("--suite", default="libero_spatial")
    r.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 20, 50])
    r.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    r.add_argument("--n-episodes", type=int, default=10)
    r.add_argument("--batch-size", type=int, default=10)
    r.add_argument("--resolution", type=int, default=256)
    r.add_argument("--policy-arg", action="append")
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("select")
    s.add_argument("--name", required=True)
    args = p.parse_args()
    run(args) if args.cmd == "run" else select(args)


if __name__ == "__main__":
    main()
