from __future__ import annotations

import json
import math
import random
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from surgicalvla.governor import duty_cycle_layers, governor
from surgicalvla.kvla.backbone import SmolVLMBackbone, TinyBackbone
from surgicalvla.kvla.data import ActionSpace, KVLADataset, collate
from surgicalvla.kvla.log import log
from surgicalvla.kvla.model import KVLA, KVLAConfig
from surgicalvla.kvla.recap import ValueModel
from surgicalvla.kvla.validate import figure, split_episodes, validate


def load_config(path: str, overrides: list[str] = ()) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_backbone(mcfg: dict) -> nn.Module:
    if mcfg.get("backbone", "smolvlm") == "tiny":
        return TinyBackbone(width=mcfg.get("tiny_width", 128), state_dim=mcfg.get("state_dim", 8))
    bb = SmolVLMBackbone(mcfg.get("vlm_id", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"), mcfg.get("vlm_layers", 16),
                         mcfg.get("state_dim", 8), mcfg.get("image_size", 512))
    added = bb.configure(mcfg.get("vlm_mode", "lora"), mcfg.get("lora_rank", 32), mcfg.get("lora_alpha", 32.0),
                         tuple(mcfg.get("lora_parts", ["text", "vision"])), mcfg.get("gradient_checkpointing", False))
    log(f"→ VLM mode {bb.mode}" + (f", {added / 1e6:.1f}M LoRA params" if added else ""))
    return bb


def build_policy(cfg: dict, labels: dict | None = None) -> KVLA:
    mcfg = cfg["model"]
    known = {f.name for f in fields(KVLAConfig)}
    kcfg = KVLAConfig(**{k: v for k, v in mcfg.get("kvla", {}).items() if k in known})
    if labels is not None:
        space = ActionSpace(**labels["space"])
        kcfg.pos_unit, kcfg.world_frame, kcfg.horizon = space.pos_unit, space.world_frame, labels["horizon"]
    model = KVLA(kcfg, build_backbone(mcfg))
    if labels is not None:
        model.set_action_stats(labels["action_mean"], labels["action_std"])
    return model


def build_value(cfg: dict) -> ValueModel:
    vcfg = dict(cfg["model"]) | cfg.get("value", {}).get("model", {})
    return ValueModel(build_backbone(vcfg), cfg.get("value", {}).get("bins", 201))


def build_data(cfg: dict, labels: dict, horizon: int, episodes: list[int] | None = None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    d = cfg["data"]
    meta = LeRobotDatasetMetadata(d["repo_id"], root=d.get("root"))
    episodes = sorted(set(labels["episode"].tolist())) if episodes is None else episodes
    space = ActionSpace(**labels["space"])
    if space.actions == "states":
        deltas = {"observation.state": [i / meta.fps for i in range(horizon + 1)]}
    else:
        deltas = {"action": [i / meta.fps for i in range(horizon)]}
    base = LeRobotDataset(d["repo_id"], root=d.get("root"), episodes=episodes, delta_timestamps=deltas)
    return KVLADataset(base, labels, space, d["image_keys"])


def param_groups(model: nn.Module, ocfg: dict) -> list[dict]:
    groups = {"vlm": [], "lora": [], "head": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone.model.") or name.startswith("backbone.patch") or name.startswith("backbone.text") \
                or name.startswith("backbone.encoder"):
            groups["lora" if "lora_" in name else "vlm"].append(p)
        else:
            groups["head"].append(p)
    lr = {"vlm": ocfg.get("lr_vlm", 1e-5), "lora": ocfg.get("lr_lora", 1e-4), "head": ocfg.get("lr", 1e-4)}
    return [{"params": v, "lr": lr[k], "name": k, "weight_decay": 0.0 if k == "lora" else ocfg.get("weight_decay", 1e-4)}
            for k, v in groups.items() if v]


def lr_lambda(step: int, warmup: int, total: int, floor: float = 0.1) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    keep = {n for n, p in model.named_parameters() if p.requires_grad} | {n for n, _ in model.named_buffers()}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep}


def save(out: Path, step: int, model, opt, sched, cfg: dict, extra: dict, keep: int = 2) -> Path:
    d = out / "checkpoints" / f"step_{step}"
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"model": trainable_state(model), "step": step, "config": cfg, **extra}, d / "model.pt")
    torch.save({"optim": opt.state_dict(), "sched": sched.state_dict(), "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, d / "state.pt")
    (out / "checkpoints" / "latest").write_text(d.name)
    olds = sorted((p for p in (out / "checkpoints").glob("step_*")), key=lambda p: int(p.name[5:]))
    for p in olds[:-keep]:
        (p / "state.pt").unlink(missing_ok=True)
    return d


def save_best(out: Path, step: int, model, cfg: dict, metrics: dict) -> Path:
    d = out / "checkpoints" / "best"
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"model": trainable_state(model), "step": step, "config": cfg, "stage": "policy"}, d / "model.pt")
    (d / "best.json").write_text(json.dumps({"step": step, **metrics}, indent=1))
    return d


def best_so_far(out: Path, key: str) -> float:
    f = out / "checkpoints" / "best" / "best.json"
    return float(json.loads(f.read_text()).get(key, float("inf"))) if f.exists() else float("inf")


def latest(out: Path) -> Path | None:
    f = out / "checkpoints" / "latest"
    return out / "checkpoints" / f.read_text().strip() if f.exists() else None


def write_csv(path: Path, step: int, rec: dict) -> None:
    import csv

    new = not path.exists()
    keys = sorted(rec)
    if not new:
        with path.open() as f:
            header = f.readline().strip().split(",")[1:]
        keys = header + [k for k in keys if k not in header]
    rows = []
    if not new and keys != header:
        with path.open() as f:
            rows = list(csv.DictReader(f))
    mode = "w" if new or rows else "a"
    with path.open(mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", *keys], extrasaction="ignore")
        if mode == "w":
            w.writeheader()
            w.writerows(rows)
        w.writerow({"step": step, **rec})


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def train(cfg: dict, stage: str = "policy", resume: bool = True) -> Path:
    from transformers import AutoTokenizer

    rcfg, ocfg, dcfg = cfg["run"], cfg["optim"], cfg["data"]
    seed_all(rcfg.get("seed", 0))
    out = Path(rcfg["out"]) / stage
    out.mkdir(parents=True, exist_ok=True)
    labels = torch.load(dcfg["labels"], weights_only=False)
    if stage == "policy" and dcfg.get("indicators") and Path(dcfg["indicators"]).exists():
        labels["indicator"] = torch.load(dcfg["indicators"], weights_only=False)["indicator"]
        log(f"→ advantage indicators from {dcfg['indicators']}")
    elif stage == "policy":
        log("→ no indicator file: every frame is I = + (precision SFT)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (build_policy(cfg, labels) if stage == "policy" else build_value(cfg)).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"→ {stage}: {n_train / 1e6:.1f}M trainable of {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    gov = governor()
    if gov is not None and gov.duty > 0:
        log(f"→ governor duty {gov.duty:.2f} on {duty_cycle_layers(model)} layers")
    tok = AutoTokenizer.from_pretrained(cfg["model"].get("vlm_id", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"))
    train_eps, val_eps = split_episodes(sorted(set(labels["episode"].tolist())), dcfg.get("val_fraction", 0.05),
                                        rcfg.get("seed", 0))
    (out / "split.json").write_text(__import__("json").dumps({"train": train_eps, "val": val_eps}))
    log(f"→ episodes: {len(train_eps)} train, {len(val_eps)} val")
    ds = build_data(cfg, labels, labels["horizon"], train_eps)
    val_loader = None
    if val_eps and stage == "policy":
        vds = build_data(cfg, labels, labels["horizon"], val_eps)
        g = torch.Generator().manual_seed(0)
        sub = torch.utils.data.Subset(vds, torch.randperm(len(vds), generator=g)[: dcfg.get("val_frames", 256)].tolist())
        val_loader = torch.utils.data.DataLoader(sub, batch_size=dcfg.get("batch_size", 8) * 2, shuffle=False, num_workers=2,
                                                 collate_fn=lambda items: collate(items, tok, dcfg.get("max_tokens", 48)))
    space = ActionSpace(**labels["space"])
    csv = out / "metrics.csv"
    loader = torch.utils.data.DataLoader(ds, batch_size=dcfg.get("batch_size", 8), shuffle=True, drop_last=True,
                                         num_workers=dcfg.get("num_workers", 4), pin_memory=True, persistent_workers=dcfg.get("num_workers", 4) > 0,
                                         collate_fn=lambda items: collate(items, tok, dcfg.get("max_tokens", 48)))
    opt = torch.optim.AdamW(param_groups(model, ocfg), betas=(0.9, 0.95), eps=1e-8)
    steps, accum = ocfg["steps"], ocfg.get("grad_accum", 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, ocfg.get("warmup", 1000), steps))
    step = 0
    ck = latest(out) if resume else None
    if ck is not None and (ck / "state.pt").exists():
        model.load_state_dict(torch.load(ck / "model.pt", weights_only=False)["model"], strict=False)
        st = torch.load(ck / "state.pt", weights_only=False)
        opt.load_state_dict(st["optim"])
        sched.load_state_dict(st["sched"])
        step = int(ck.name[5:])
        log(f"↻ resumed {stage} from {ck}")
    if stage == "policy" and cfg.get("init_from"):
        model.load_state_dict(torch.load(cfg["init_from"], weights_only=False)["model"], strict=False)
        log(f"→ initialised from anchor {cfg['init_from']}")
    run = None
    if rcfg.get("wandb", True):
        try:
            import wandb

            run = wandb.init(entity=rcfg.get("wandb_entity"), project=rcfg.get("wandb_project", "surgicalvla-k"), name=f"{rcfg.get('name', 'kvla')}-{stage}",
                             config=cfg, resume="allow", id=rcfg.get("wandb_id"), dir=str(out),
                             mode=rcfg.get("wandb_mode", "online"))
        except Exception as e:
            log(f"⚠ W&B disabled: {e}")
    model.train()
    it, t0, logs_acc, best = iter(loader), time.time(), {}, best_so_far(out, "val/end_pos_err")
    while step < steps:
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, logs = model(batch)
            (loss / accum).backward()
            for k, v in logs.items():
                logs_acc[k] = logs_acc.get(k, 0.0) + v / accum
        gnorm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], ocfg.get("clip", 1.0))
        opt.step()
        sched.step()
        step += 1
        slept = gov.throttle() if gov is not None else 0.0
        if step % rcfg.get("log_every", 50) == 0 or step == 1:
            dt = time.time() - t0
            rec = {f"{stage}/{k}": v / (1 if step == 1 else rcfg.get("log_every", 50)) for k, v in logs_acc.items()}
            rec |= {f"{stage}/grad_norm": float(gnorm), f"{stage}/lr": sched.get_last_lr()[0], "throttle_s": slept}
            if gov is not None:
                rec |= gov.stats()
            log(f"· {stage} {step}/{steps} loss {rec.get(f'{stage}/loss', rec.get(f'{stage}/value_ce', 0)):.4f} "
                f"gn {float(gnorm):.2f} {dt:.0f}s")
            if val_loader is not None and (step % rcfg.get("val_every", 1000) == 0 or step == 1):
                vrec, sample = validate(model, val_loader, space, device, rcfg.get("val_batches", 8),
                                        cfg["model"].get("kvla", {}).get("denoise_steps", 10))
                rec |= vrec
                png = figure(sample, step, out / "viz" / f"step_{step:06d}.png", rcfg.get("unit", "m"))
                arrow = "↑" if vrec["val/end_pos_err"] < best else "·"
                if vrec["val/end_pos_err"] < best:
                    best = vrec["val/end_pos_err"]
                    save_best(out, step, model, cfg, {k: v for k, v in vrec.items() if isinstance(v, float)})
                log(f"{arrow} val {step}: end err {vrec['val/end_pos_err']:.4f}, prior {vrec['val/prior_end_pos_err']:.4f}, "
                    f"rot {vrec['val/rot_err_deg']:.2f}°, grip {vrec['val/grip_acc']:.3f}, mode {vrec['val/mode_acc']:.3f}, "
                    f"target {vrec['val/target_pos_err']:.4f}")
                if run is not None:
                    import wandb

                    rec["val/chunks"] = wandb.Image(str(png))
            write_csv(csv, step, {k: v for k, v in rec.items() if isinstance(v, (int, float))})
            if run is not None:
                run.log(rec, step=step)
            logs_acc = {}
        if step % rcfg.get("save_every", 2000) == 0 or step == steps:
            d = save(out, step, model, opt, sched, cfg, {"stage": stage}, rcfg.get("keep", 2))
            log(f"✓ saved {d}")
    if run is not None:
        run.finish()
    return latest(out)


def load_policy(ckpt: str | Path, device="cuda") -> KVLA:
    ckpt = Path(ckpt)
    if (ckpt / "checkpoints").exists():
        ckpt = latest(ckpt)
    blob = torch.load(ckpt / "model.pt", weights_only=False, map_location="cpu")
    cfg = blob["config"]
    labels = torch.load(cfg["data"]["labels"], weights_only=False)
    model = build_policy(cfg, labels)
    missing = model.load_state_dict(blob["model"], strict=False)
    bad = [k for k in missing.unexpected_keys]
    if bad:
        raise RuntimeError(f"unexpected keys in checkpoint: {bad[:5]}")
    return model.to(device).eval()


def load_value(ckpt: str | Path, device="cuda") -> ValueModel:
    ckpt = Path(ckpt)
    if (ckpt / "checkpoints").exists():
        ckpt = latest(ckpt)
    blob = torch.load(ckpt / "model.pt", weights_only=False, map_location="cpu")
    model = build_value(blob["config"])
    model.load_state_dict(blob["model"], strict=False)
    return model.to(device).eval()


__all__ = ["build_data", "build_policy", "build_value", "latest", "load_config", "load_policy", "load_value",
           "lr_lambda", "param_groups", "save", "train", "trainable_state"]
