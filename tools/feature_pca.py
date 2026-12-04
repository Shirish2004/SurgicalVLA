from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel

import surgicalvla.modules.configuration_smolvla_moe  # noqa: F401
from surgicalvla.governor import stamp, throttle
from surgicalvla.modules.modeling_smolvla_moe import SmolVLAMoEPolicy

RELEASED = "lerobot/smolvla_libero"
RELEASED_REV = "a24f1f380461b665158d52acd140152c79e8b36d"
OURS = "outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000"
CAMERA_MAP = {"observation.images.image": "observation.images.camera1",
              "observation.images.image2": "observation.images.camera2"}


class Capture:
    def __init__(self, n_patches: int):
        self.n_patches = n_patches
        self.offset = 0
        self.chunk = 50
        self.reset()

    def reset(self) -> None:
        self.attn: list[torch.Tensor] = []
        self.prefix_out: torch.Tensor | None = None
        self.expert_out: torch.Tensor | None = None
        self.vis_in: torch.Tensor | None = None
        self.obj: torch.Tensor | None = None

    def on_attention(self, probs: torch.Tensor) -> None:
        q, k = probs.shape[-2:]
        if q == self.chunk and k != q and k >= self.offset + self.n_patches:
            self.attn.append(probs[..., self.offset:self.offset + self.n_patches].float().mean(dim=(1, 2)))


def patch_attention(cap: Capture) -> None:
    original = SmolVLMWithExpertModel.eager_attention_forward

    def eager(self, attention_mask, batch_size, head_dim, query_states, key_states, value_states):
        groups = self.num_attention_heads // self.num_key_value_heads
        k = key_states.repeat_interleave(groups, dim=2).float().transpose(1, 2)
        q = query_states.float().transpose(1, 2)
        w = torch.matmul(q, k.transpose(2, 3)) * head_dim ** -0.5
        w = torch.where(attention_mask[:, None], w, torch.finfo(w.dtype).min)
        cap.on_attention(torch.softmax(w, dim=-1))
        return original(self, attention_mask, batch_size, head_dim, query_states, key_states, value_states)

    SmolVLMWithExpertModel.eager_attention_forward = eager


def hook(policy, cap: Capture) -> None:
    model = policy.model
    vwe = model.vlm_with_expert

    def on_image(_m, _a, out):
        if cap.vis_in is None:
            cap.vis_in = out.detach().float()

    forward = vwe.forward

    def on_forward(*args, **kwargs):
        out = forward(*args, **kwargs)
        embeds = kwargs.get("inputs_embeds", args[3] if len(args) > 3 else None)
        if cap.prefix_out is None and embeds is not None and embeds[0] is not None and embeds[1] is None:
            cap.prefix_out = out[0][0].detach().float()
        return out

    def on_out_proj(_m, args, _out):
        cap.expert_out = args[0].detach().float()

    vwe.embed_image = _wrap(vwe.embed_image, on_image)
    vwe.forward = on_forward
    model.action_out_proj.register_forward_hook(on_out_proj)
    if hasattr(model, "object_features"):
        original = model.object_features

        def object_features(*a, **k):
            feats = original(*a, **k)
            tok = getattr(feats, "tokens", None)
            if tok is not None:
                cap.obj = tok.detach().float()
            return feats

        model.object_features = object_features


def _wrap(fn, cb):
    def call(*a, **k):
        out = fn(*a, **k)
        cb(None, a, out)
        return out
    return call


def labels(ds: LeRobotDataset, episodes: list[int]) -> dict[int, dict]:
    hf = ds.hf_dataset.with_format("numpy")
    ep_col = np.asarray(hf["episode_index"]).reshape(-1)
    out = {}
    for ep in episodes:
        idx = np.flatnonzero(ep_col == ep)
        act = np.stack(hf.select(idx)["action"])
        st = np.stack(hf.select(idx)["observation.state"])
        task = int(np.asarray(hf.select(idx[:1])["task_index"]).reshape(-1)[0])
        close = act[:, -1] > 0
        t_grasp = int(np.argmax(close)) if close.any() else len(close) - 1
        after = np.flatnonzero(~close[t_grasp:])
        t_release = t_grasp + int(after[0]) if len(after) else len(close) - 1
        n = len(close)
        frames = {0: [t_grasp // 3, 2 * t_grasp // 3], 1: [max(t_grasp - 2, 0), min(t_grasp + 4, n - 1)],
                  2: [t_grasp + (t_release - t_grasp) // 3, t_grasp + 2 * (t_release - t_grasp) // 3],
                  3: [max(t_release - 2, 0), min(t_release + 4, n - 1)]}
        out[ep] = {"task": task, "frames": frames, "grasp_xyz": st[t_grasp, :3], "place_xyz": st[t_release, :3],
                   "eef": st[:, :3], "gripper_next": close.astype(int), "len": n}
    return out


def pick_episodes(ds: LeRobotDataset, pool: list[int], per_task: int, ok=lambda e: True) -> list[int]:
    hf = ds.hf_dataset.with_format("numpy")
    ep_col = np.asarray(hf["episode_index"]).reshape(-1)
    task_col = np.asarray(hf["task_index"]).reshape(-1)
    first_task = {int(e): int(task_col[np.argmax(ep_col == e)]) for e in pool}
    chosen: dict[int, list[int]] = {}
    for e in sorted(pool):
        chosen.setdefault(first_task[e], [])
        if len(chosen[first_task[e]]) < per_task and ok(e):
            chosen[first_task[e]].append(e)
    return sorted(e for v in chosen.values() for e in v)


def load(model: str, device: str):
    if model == "smolvla":
        policy = SmolVLAPolicy.from_pretrained(RELEASED, revision=RELEASED_REV)
        path, rev = RELEASED, RELEASED_REV
    else:
        policy = SmolVLAMoEPolicy.from_pretrained(OURS)
        path, rev = OURS, None
    policy.config.device = device
    policy.to(device).eval()
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=path, pretrained_revision=rev,
                                      preprocessor_overrides={"device_processor": {"device": device},
                                                              "rename_observations_processor": {"rename_map": CAMERA_MAP}})
    return policy, pre


def sidecar(policy):
    from scripts.train import cache_expectations
    from surgicalvla.pseudolabels.reader import SidecarTargets
    from surgicalvla.utils.config import load_config

    cfg = load_config(str(ROOT / "evolution/configs/full_25k.yaml"))
    c = policy.config
    return SidecarTargets(str(ROOT / cfg["aux"]["sidecar_root"]), "lerobot/libero",
                          expect=cache_expectations(cfg, c), feat_dim=c.aux_feat_dim,
                          num_phases=c.num_phases, object_input=c.object_input)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["smolvla", "surgicalvla"], required=True)
    p.add_argument("--per_task", type=int, default=5)
    p.add_argument("--out", default="analysis/xai")
    p.add_argument("--max_episodes", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("SVLA_CPU_THREADS", "12")))
    ds = LeRobotDataset("lerobot/libero", root=str(ROOT / "data/libero"))
    pool = json.loads((ROOT / "configs/data/libero_libero_spatial_episodes.json").read_text())
    policy, pre = load(a.model, a.device)
    reader = sidecar(policy) if a.model == "surgicalvla" else None
    probe = ROOT / "results/pca_probe_frames.json"
    if probe.exists():
        episodes = sorted(int(e) for e in json.loads(probe.read_text()))
    elif reader is not None:
        episodes = pick_episodes(ds, pool, a.per_task, ok=lambda e: reader.frame_inputs(e, 0) is not None)
    else:
        sys.exit("run --model surgicalvla first: it fixes the probe episodes to ones with cached object inputs")
    episodes = episodes[: a.max_episodes] if a.max_episodes else episodes
    lab = labels(ds, episodes)
    if not probe.exists() and not a.max_episodes:
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text(json.dumps({str(e): {str(k): [int(x) for x in v] for k, v in lab[e]["frames"].items()}
                                     for e in episodes}, indent=1))
    start = getattr(policy.model, "global_image_start_token", None)
    special = bool(getattr(policy.config, "add_image_special_tokens", False)) and start is not None
    cap = Capture(n_patches=64)
    cap.offset = int(start.numel()) if special else 0
    patch_attention(cap)
    hook(policy, cap)
    ep_col = np.asarray(ds.hf_dataset.with_format("numpy")["episode_index"]).reshape(-1)
    starts = {int(e): int(np.argmax(ep_col == e)) for e in episodes}
    cap.chunk = int(policy.config.chunk_size)
    rows: dict[str, list] = {k: [] for k in ["ep", "frame", "task", "phase", "grip", "grasp", "place", "offset", "prog",
                                             "vis_in", "patch_out", "ctx", "expert", "attn", "obj", "image"]}
    t0 = time.time()
    for ep in episodes:
        n = lab[ep]["len"]
        for ph, f in sorted((ph, f) for ph, fs in lab[ep]["frames"].items() for f in fs):
            item = ds[starts[ep] + f]
            batch = {k: v[None] if torch.is_tensor(v) else v for k, v in item.items()
                     if k.startswith("observation.")}
            batch["task"] = [item["task"]]
            batch = pre(batch)
            if reader is not None:
                batch.update({k: v.to(a.device) for k, v in reader.for_batch([ep], [f]).items()})
            cap.reset()
            policy.reset()
            with torch.inference_mode():
                policy.predict_action_chunk(batch, noise=torch.randn(1, policy.config.chunk_size,
                                                                     policy.config.max_action_dim,
                                                                     generator=torch.Generator().manual_seed(f)).to(a.device))
            throttle()
            po = cap.prefix_out[0]
            if not rows["ep"]:
                stamp("→", f"{a.model}: prefix {tuple(po.shape)}, image offset {cap.offset}, attention maps {len(cap.attn)}, "
                           f"object tokens {None if cap.obj is None else tuple(cap.obj.shape)}")
            rows["ep"].append(ep)
            rows["frame"].append(f)
            rows["task"].append(lab[ep]["task"])
            rows["phase"].append(int(ph))
            rows["offset"].append(lab[ep]["grasp_xyz"] - lab[ep]["eef"][f])
            rows["grip"].append(int(lab[ep]["gripper_next"][min(f + 10, n - 1)]))
            rows["grasp"].append(lab[ep]["grasp_xyz"])
            rows["place"].append(lab[ep]["place_xyz"])
            rows["prog"].append(f / n)
            rows["vis_in"].append(cap.vis_in[0].cpu().numpy().astype(np.float16))
            rows["patch_out"].append(po[cap.offset:cap.offset + 64].cpu().numpy().astype(np.float16))
            rows["ctx"].append(po.mean(0).cpu().numpy())
            rows["expert"].append(cap.expert_out[0].mean(0).cpu().numpy())
            rows["attn"].append(torch.stack(cap.attn).mean(0)[0].cpu().numpy() if cap.attn else np.zeros(64))
            rows["obj"].append(cap.obj[0].flatten().cpu().numpy() if cap.obj is not None else np.zeros(1))
            rows["image"].append((item["observation.images.image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        stamp("✓", f"{a.model} episode {ep} ({len(rows['ep'])} frames, {time.time() - t0:.0f}s)")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"features_{a.model}.npz", **{k: np.stack(v) for k, v in rows.items()})
    stamp("✓", f"wrote {out / f'features_{a.model}.npz'}")


if __name__ == "__main__":
    main()
