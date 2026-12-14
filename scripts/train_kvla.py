from __future__ import annotations

import argparse

import torch

from surgicalvla.kvla.log import log
from surgicalvla.kvla.recap import RecapConfig
from surgicalvla.kvla.train import build_data, latest, load_config, load_value, train
from pathlib import Path


def indicators_stage(cfg: dict) -> None:
    from transformers import AutoTokenizer

    from surgicalvla.kvla.data import collate
    from surgicalvla.kvla.indicators import compute_indicators, frame_values, save_indicators

    labels = torch.load(cfg["data"]["labels"], weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vm = load_value(Path(cfg["run"]["out"]) / "value", device)
    tok = AutoTokenizer.from_pretrained(cfg["model"].get("vlm_id", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"))
    ds = build_data(cfg, labels, labels["horizon"])
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg["data"].get("batch_size", 8) * 2, shuffle=False,
                                         num_workers=cfg["data"].get("num_workers", 4),
                                         collate_fn=lambda items: collate(items, tok))
    vals, rows = frame_values(vm, loader, device)
    values = torch.zeros(len(labels["episode"]))
    values[rows] = vals
    rc = RecapConfig(**cfg.get("recap", {}))
    save_indicators(cfg["data"]["indicators"], compute_indicators(labels, values, rc))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train SurgicalVLA-K: value model, advantage indicators, policy.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["value", "indicators", "policy", "all"], default="policy")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides, e.g. optim.steps=1000")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    stages = ["value", "indicators", "policy"] if args.stage == "all" else [args.stage]
    for stage in stages:
        log(f"→ stage {stage}")
        if stage == "indicators":
            indicators_stage(cfg)
        else:
            if stage == "value" and cfg.get("value", {}).get("optim"):
                cfg = cfg | {"optim": cfg["optim"] | cfg["value"]["optim"]}
            ck = train(cfg, stage, resume=not args.no_resume)
            log(f"✓ {stage} done: {ck}")


if __name__ == "__main__":
    main()
