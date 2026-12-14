from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from surgicalvla.governor import throttle
from surgicalvla.kvla.data import ActionSpace
from surgicalvla.kvla.log import log
from surgicalvla.kvla.surrol import LEVEL_TASKS, SurgRunner, SurRoLClient, rollout, write_video
from surgicalvla.kvla.train import load_policy


def pending(run: Path, every: int, done: set[int]) -> list[Path]:
    steps = []
    for d in (run / "checkpoints").glob("step_*"):
        n = int(d.name[5:])
        if n % every == 0 and n not in done and (d / "model.pt").exists():
            steps.append((n, d))
    return [d for _, d in sorted(steps)]


def evaluate(ckpt: Path, env: SurRoLClient, tasks: list[str], seeds: list[int], out: Path, args, tok) -> dict:
    step = int(ckpt.name[5:])
    model = load_policy(ckpt)
    labels = torch.load(torch.load(ckpt / "model.pt", weights_only=False, map_location="cpu")["config"]["data"]["labels"],
                        weights_only=False)
    runner = SurgRunner(model, ActionSpace(**labels["space"]), tok, args.n_exec, args.steps, args.beta)
    d = out / f"step_{step:06d}"
    results = []
    for task in tasks:
        for seed in seeds:
            t0 = time.time()
            r = rollout(env, runner, task, seed, throttle)
            frames = r.pop("frames")
            name = f"{task}_seed{seed}_{'success' if r['success'] else 'fail'}.mp4"
            write_video(d / name, frames, args.fps)
            results.append(r | {"video": name, "seconds": round(time.time() - t0, 1)})
            log(f"{'✓' if r['success'] else '✗'} step {step} {task} seed {seed}: {r['steps']} steps, {r['calls']} calls")
    per_task = {t: sum(r["success"] for r in results if r["task"] == t) / len(seeds) for t in tasks}
    summary = {"step": step, "checkpoint": str(ckpt), "success": sum(per_task.values()) / len(tasks),
               "per_task": per_task, "episodes": results, "n_exec": args.n_exec, "seeds": seeds}
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    del model, runner
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Watch a SurgicalVLA-K run and roll out every Nth checkpoint in SurRoL, "
                                             "storing videos and success rates offline.")
    ap.add_argument("--run", required=True, help="policy run dir containing checkpoints/")
    ap.add_argument("--level", default="level_21", choices=sorted(LEVEL_TASKS))
    ap.add_argument("--tasks", nargs="+", default=None, help="subset of the level's tasks, e.g. T2-1")
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[45, 46])
    ap.add_argument("--n-exec", type=int, default=10)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--fps", type=int, default=5)
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--until", type=int, default=None, help="stop after evaluating this step")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    run = Path(args.run)
    out = run / "rollouts"
    out.mkdir(parents=True, exist_ok=True)
    done = {int(p.parent.name[5:]) for p in out.glob("step_*/summary.json")}
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    tasks = args.tasks or list(LEVEL_TASKS[args.level])
    log(f"→ watching {run} every {args.every} steps: {tasks} × seeds {args.seeds}")
    with SurRoLClient.spawn(log_path=out / "server.log") as env:
        while True:
            for ckpt in pending(run, args.every, done):
                s = evaluate(ckpt, env, tasks, args.seeds, out, args, tok)
                done.add(s["step"])
                row = {"step": s["step"], "success": s["success"], **{f"success/{k}": v for k, v in s["per_task"].items()}}
                new = not (out / "success.csv").exists()
                with open(out / "success.csv", "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)
                log(f"✓ rollouts step {s['step']}: success {s['success']:.2f} {s['per_task']}")
                if args.until is not None and s["step"] >= args.until:
                    return
            if args.once:
                return
            time.sleep(args.poll)


if __name__ == "__main__":
    main()
