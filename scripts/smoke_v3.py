from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from smoke_full_arch import LIBERO_LAYOUT, V2, batch_for, build  # noqa: E402


def fit_boundary(policy) -> None:
    b = policy.model.boundary
    if b is None:
        return
    rng = np.random.default_rng(0)
    traj = {}
    for e in range(3):
        st = np.zeros((40, 8), np.float32)
        st[:, 3:6] = np.array([np.pi, 0, 0]) + rng.normal(0, 0.05, (40, 3))
        traj[e] = (st, rng.normal(0, 0.2, (40, 7)).astype(np.float32))
    b.fit(traj, 0.99)


def run(name: str, device: str) -> dict:
    policy = build("dense", device, **LIBERO_LAYOUT, **V2[name])
    fit_boundary(policy)
    batch = batch_for(policy, 2, device)
    tok = policy.model._tokenizer()
    lang = tok(["pick up the black bowl and place it on the plate\n", "open the top drawer and put the bowl inside\n"],
               return_tensors="pt", padding="max_length", max_length=policy.config.tokenizer_max_length)
    batch["observation.language.tokens"] = lang.input_ids.to(device)
    batch["observation.language.attention_mask"] = lang.attention_mask.bool().to(device)
    policy.train()
    loss, metrics = policy.forward(batch)
    loss.backward()
    grads = {k: float(p.grad.norm()) for k, p in policy.named_parameters() if p.grad is not None and
             any(t in k for t in ("termination", "lang_film", "boundary"))}
    policy.eval()
    obs = {k: v[:1] for k, v in batch.items() if k.startswith("observation.") or k.startswith("obj_")}
    obs["task"] = batch["task"][:1]
    with torch.no_grad():
        for _ in range(3):
            chunk = policy.predict_action_chunk(obs)
    return {"variant": name, "loss": float(loss.detach()), "terms": sorted(k for k in metrics if k.endswith("_loss") or k == "lang_gap"),
            "grad_modules": sorted({k.split(".")[1] for k in grads}), "chunk_shape": list(chunk.shape),
            "finite": bool(torch.isfinite(chunk).all()), "termination": {k: v.tolist() for k, v in policy.model.last_termination.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["full_v3"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/smoke/v3.json")
    a = ap.parse_args()
    rows = [run(v, a.device) for v in a.variants]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"✓ {json.dumps(r)}")


if __name__ == "__main__":
    main()
