from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import surgicalvla.modules.configuration_smolvla_moe  # noqa: E402,F401
from surgicalvla.governor import throttle  # noqa: E402


def load(path: str, device: str):
    from lerobot.policies.factory import get_policy_class
    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
    return policy.to(device).eval()


def fake_batch(policy, device: str, b: int = 1) -> dict:
    cfg = policy.config
    batch = {}
    for k, f in cfg.image_features.items():
        batch[k] = torch.rand(b, *f.shape, device=device)
    batch["observation.state"] = torch.zeros(b, cfg.robot_state_feature.shape[0], device=device)
    tok = policy.model._tokenizer() if hasattr(policy.model, "_tokenizer") else None
    ids = tok("pick up the black bowl and place it on the plate", return_tensors="pt") if tok else None
    n = ids["input_ids"].shape[1] if ids else 16
    batch["observation.language.tokens"] = (ids["input_ids"] if ids else torch.ones(1, n, dtype=torch.long)).to(device).expand(b, -1)
    batch["observation.language.attention_mask"] = torch.ones(b, n, dtype=torch.bool, device=device)
    batch["task"] = ["pick up the black bowl and place it on the plate"] * b
    return batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    policy = load(a.checkpoint, a.device)
    total = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for n, p in policy.named_parameters() if p.requires_grad)
    batch = fake_batch(policy, a.device)
    from torch.utils.flop_counter import FlopCounterMode

    with torch.inference_mode():
        policy.reset()
        with FlopCounterMode(display=False) as fc:
            policy._get_action_chunk(batch)
        flops = fc.get_total_flops()
        torch.cuda.reset_peak_memory_stats()
        lat = []
        for _ in range(a.iters):
            throttle()
            policy.reset()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            policy._get_action_chunk(batch)
            torch.cuda.synchronize()
            lat.append(time.perf_counter() - t0)
    lat = np.asarray(lat[3:]) * 1e3
    out = {"checkpoint": a.checkpoint, "params_total": total, "params_trainable_flag": trainable,
           "gflops_per_chunk": flops / 1e9, "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
           "chunk_ms_mean": float(lat.mean()), "chunk_ms_p95": float(np.quantile(lat, 0.95)),
           "chunk_ms_p99": float(np.quantile(lat, 0.99)), "chunk_hz": float(1000 / lat.mean())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"✓ {json.dumps(out)}")


if __name__ == "__main__":
    main()
