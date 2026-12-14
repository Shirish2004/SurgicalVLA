from __future__ import annotations

from pathlib import Path

import torch

from surgicalvla.kvla.log import log
from surgicalvla.kvla.recap import Episode, RecapConfig, advantages, indicators


@torch.no_grad()
def frame_values(value_model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    vals, idx = [], []
    for batch in loader:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            vals.append(value_model.value(b).float().cpu())
        idx.append(batch["row"])
    return torch.cat(vals), torch.cat(idx)


def compute_indicators(labels: dict, values: torch.Tensor, cfg: RecapConfig) -> dict:
    episodes, rewards, vals = [], [], []
    order = []
    for ep in labels["episode"].unique().tolist():
        rows = torch.nonzero(labels["episode"] == ep).flatten()
        rows = rows[labels["frame"][rows].argsort()]
        success = bool(labels.get("success", torch.ones_like(labels["episode"], dtype=torch.bool))[rows[0]])
        interv = labels["intervention"][rows] if "intervention" in labels else None
        episodes.append(Episode(int(labels["task"][rows[0]]), len(rows), success, interv))
        rewards.append(labels["reward"][rows])
        vals.append(values[rows])
        order.append(rows)
    adv = advantages(rewards, vals, cfg.n_step)
    ind, thr = indicators(episodes, adv, cfg)
    out = torch.zeros(len(labels["episode"]), dtype=torch.long)
    a_out = torch.zeros(len(labels["episode"]))
    for rows, i, a in zip(order, ind, adv):
        out[rows], a_out[rows] = i, a
    return {"indicator": out, "advantage": a_out, "thresholds": thr, "config": cfg.__dict__}


def save_indicators(path: str | Path, result: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    pos = (result["indicator"] == 2).float().mean()
    log(f"✓ indicators → {path}: {pos:.1%} positive, thresholds {result['thresholds']}")


__all__ = ["compute_indicators", "frame_values", "save_indicators"]
