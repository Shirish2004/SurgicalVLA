from __future__ import annotations

import math
from pathlib import Path

import torch

from surgicalvla.kvla.data import ActionSpace
from surgicalvla.kvla.flow import POSITIVE
from surgicalvla.kvla.prior import kinematic_prior
from surgicalvla.kvla.se3 import compose_chunk, geodesic_angle, rot6d_to_matrix


def split_episodes(episodes: list[int], fraction: float, seed: int) -> tuple[list[int], list[int]]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(episodes), generator=g).tolist()
    n_val = max(1, int(round(len(episodes) * fraction))) if fraction > 0 else 0
    val = sorted(episodes[i] for i in perm[:n_val])
    return sorted(set(episodes) - set(val)), val


def chunk_errors(pred: torch.Tensor, gt: torch.Tensor, batch: dict, space: ActionSpace,
                 valid: torch.Tensor | None) -> dict[str, torch.Tensor]:
    p0, r0 = batch["eef_pos"].float(), batch["eef_rot"].float()
    pp, pr = compose_chunk(p0, r0, pred[..., :3] * space.pos_unit, pred[..., 3:9], space.world_frame)
    gp, gr = compose_chunk(p0, r0, gt[..., :3] * space.pos_unit, gt[..., 3:9], space.world_frame)
    v = torch.ones(gt.shape[:2], device=gt.device) if valid is None else valid.float()
    pos = (pp - gp).norm(dim=-1)
    rot = torch.rad2deg(geodesic_angle(pr, gr))
    grip = ((pred[..., 9] > 0.5) == (gt[..., 9] > 0.5)).float()
    last = (v.cumsum(1).argmax(1))
    idx = torch.arange(gt.shape[0], device=gt.device)
    return {"pos_err": (pos * v).sum(1) / v.sum(1).clamp_min(1), "end_pos_err": pos[idx, last],
            "rot_err_deg": (rot * v).sum(1) / v.sum(1).clamp_min(1), "grip_acc": (grip * v).sum(1) / v.sum(1).clamp_min(1),
            "traj_pred": pp, "traj_gt": gp}


@torch.no_grad()
def validate(model, loader, space: ActionSpace, device, max_batches: int = 8, steps: int = 10) -> tuple[dict, dict]:
    model.eval()
    acc: dict[str, list] = {}
    keep = None
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        b["indicator"] = torch.full((b["state"].shape[0],), POSITIVE, device=device, dtype=torch.long)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, logs = model(b)
            gen = torch.Generator(device=device).manual_seed(i)
            out = model.sample(b, steps=steps, generator=gen)
        valid = b.get("action_valid")
        pred = out["actions"].float()
        e = chunk_errors(pred, b["action"].float(), b, space, valid)
        c = model.config
        p_goal = b["eef_pos"].float() + out["target_dpos"].float()
        r_goal = b["eef_rot"].float() @ rot6d_to_matrix(out["target_rot6d"].float())
        src = kinematic_prior(b["eef_pos"].float(), b["eef_rot"].float(), p_goal, r_goal, c.horizon,
                              b["gripper"].float(), None, c.max_step, c.pos_unit, c.world_frame)
        ep = chunk_errors(src.float(), b["action"].float(), b, space, valid)
        tgt = b["target_pos"] - b["eef_pos"] - out["target_dpos"].float()
        r_t = b["eef_rot"].transpose(-1, -2) @ rot6d_to_matrix(b["target_rot6d"])
        tgt_rot = torch.rad2deg(geodesic_angle(rot6d_to_matrix(out["target_rot6d"].float()), r_t))
        mode_acc = (out["mode_probs"].argmax(-1) == b["mode"]).float()
        rows = {f"val/{k}": v for k, v in logs.items()}
        for k in ("pos_err", "end_pos_err", "rot_err_deg", "grip_acc"):
            acc.setdefault(f"val/{k}", []).append(e[k].mean().item())
            acc.setdefault(f"val/prior_{k}", []).append(ep[k].mean().item())
        acc.setdefault("val/target_pos_err", []).append(tgt.norm(dim=-1).mean().item())
        acc.setdefault("val/target_rot_err_deg", []).append(tgt_rot.mean().item())
        acc.setdefault("val/mode_acc", []).append(mode_acc.mean().item())
        acc.setdefault("val/sigma_mean", []).append(out["sigma"].float().mean().item())
        for k, v in rows.items():
            acc.setdefault(k, []).append(v)
        if keep is None:
            keep = {"gt": e["traj_gt"][:4].cpu(), "pred": e["traj_pred"][:4].cpu(), "prior": ep["traj_pred"][:4].cpu(),
                    "p0": b["eef_pos"][:4].float().cpu(), "goal": (b["eef_pos"] + out["target_dpos"]).float()[:4].cpu(),
                    "goal_gt": b["target_pos"][:4].float().cpu(), "grip_gt": b["action"][:4, :, 9].float().cpu(),
                    "grip_pred": pred[:4, :, 9].cpu(), "task": b.get("task", [""] * 4)[:4],
                    "images": b["images"][:4, 0].float().cpu()}
    model.train()
    return {k: sum(v) / len(v) for k, v in acc.items()}, keep or {}


def figure(sample: dict, step: int, path: Path, unit: str = "m"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(4, sample["gt"].shape[0])
    fig, axes = plt.subplots(3, n, figsize=(4.2 * n, 10.5), squeeze=False)
    for j in range(n):
        img = sample["images"][j].permute(1, 2, 0).clamp(0, 1).numpy()
        axes[0, j].imshow(img)
        axes[0, j].set_title(str(sample["task"][j])[:40], fontsize=9)
        axes[0, j].axis("off")
        ax = axes[1, j]
        for key, style, lab in (("gt", "-", "demo"), ("pred", "-", "policy"), ("prior", "--", "kinematic prior")):
            t = torch.cat([sample["p0"][j][None], sample[key][j]], 0).numpy()
            ax.plot(t[:, 0], t[:, 1], style, marker=".", ms=3, label=lab)
        ax.scatter(*sample["goal"][j][:2].numpy(), marker="x", color="k", label="T̂")
        ax.scatter(*sample["goal_gt"][j][:2].numpy(), marker="+", color="r", s=80, label="T (self-derived)")
        ax.set_xlabel(f"x [{unit}]")
        ax.set_ylabel(f"y [{unit}]")
        ax.axis("equal")
        if j == 0:
            ax.legend(fontsize=7)
        ax = axes[2, j]
        ax.plot(sample["grip_gt"][j].numpy(), label="demo closure")
        ax.plot(sample["grip_pred"][j].numpy(), label="policy closure")
        ax.set_ylim(-0.1, 1.1)
        ax.set_xlabel("chunk step")
        if j == 0:
            ax.legend(fontsize=7)
    fig.suptitle(f"SurgicalVLA-K validation chunks, step {step}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


__all__ = ["chunk_errors", "figure", "split_episodes", "validate"]
