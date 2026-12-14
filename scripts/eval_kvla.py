from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from surgicalvla.governor import throttle
from surgicalvla.kvla.data import ActionSpace
from surgicalvla.kvla.log import log
from surgicalvla.kvla.runner import KVLARunner
from surgicalvla.kvla.safety import SafetyLimits
from surgicalvla.kvla.train import load_config, load_policy
from surgicalvla.rl.benchmarks import SUITE_HORIZONS
from surgicalvla.rl.env import LiberoClient

DUMMY = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Roll out SurgicalVLA-K in LIBERO and write per-task success.")
    ap.add_argument("--checkpoint", required=True, help="run dir (…/policy) or a step_N dir")
    ap.add_argument("--config", default=None, help="eval overrides come from this config's eval block")
    ap.add_argument("--suite", default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-exec", type=int, default=None)
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", action="store_true", help="store per-episode outcome and length for RECAP")
    args = ap.parse_args()
    model = load_policy(args.checkpoint)
    blob_cfg = load_config(args.config) if args.config else None
    ecfg = (blob_cfg or {}).get("eval", {})
    labels = torch.load(model_cfg_labels(args.checkpoint), weights_only=False)
    space = ActionSpace(**labels["space"])
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
    limits = SafetyLimits(**ecfg["safety"]) if ecfg.get("safety") else None
    n_exec = args.n_exec or ecfg.get("n_exec", 10)
    runner = KVLARunner(model, space, tok, n_exec, args.adaptive, args.steps or ecfg.get("denoise_steps"),
                        args.beta if args.beta is not None else ecfg.get("cfg_beta"), limits)
    suite = args.suite or ecfg.get("suite", "libero_spatial")
    n_eps = args.episodes or ecfg.get("episodes_per_task", 50)
    size = ecfg.get("camera_size", 256)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, records = {}, []
    with LiberoClient.spawn(camera_height=size, camera_width=size) as env:
        for task in env.list_tasks(suite):
            wins = 0
            for ep in range(n_eps):
                runner.reset()
                obs = env.reset(suite, task.name, ep, args.seed)
                for _ in range(10):
                    obs = env.step(DUMMY).observation
                success, t, t0 = False, 0, time.time()
                while t < SUITE_HORIZONS[suite]:
                    res = env.step(runner.act(obs.images, obs.agent_pos, obs.language))
                    obs, t = res.observation, t + 1
                    throttle()
                    if res.success:
                        success = True
                        break
                    if res.done:
                        break
                wins += success
                records.append({"task": task.index, "name": task.name, "episode": ep, "seed": args.seed,
                                "success": success, "steps": t, "calls": runner.calls, "seconds": time.time() - t0})
                log(f"{'✓' if success else '✗'} {task.name} ep {ep}: {t} steps, {runner.calls} calls")
            results[task.name] = wins / n_eps
            log(f"→ {task.name}: {wins}/{n_eps}")
    mean = sum(results.values()) / len(results)
    summary = {"suite": suite, "checkpoint": str(args.checkpoint), "seed": args.seed, "episodes_per_task": n_eps,
               "n_exec": n_exec, "adaptive": args.adaptive, "success": mean, "per_task": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if args.record:
        (out / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    log(f"✓ {suite} success {mean:.1%} → {out / 'summary.json'}")


def model_cfg_labels(ckpt: str) -> str:
    from surgicalvla.kvla.train import latest

    p = Path(ckpt)
    if (p / "checkpoints").exists():
        p = latest(p)
    return torch.load(p / "model.pt", weights_only=False, map_location="cpu")["config"]["data"]["labels"]


if __name__ == "__main__":
    main()
