from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from surgicalvla.kvla.data import ActionSpace, calibrate, chunk_from_states, episode_labels, to_model_action
from surgicalvla.kvla.log import log
from surgicalvla.kvla.recap import Episode, RecapConfig, episode_targets


def load_frames(root: Path, episodes: set[int] | None) -> dict[int, dict[str, np.ndarray]]:
    cols = ["observation.state", "action", "episode_index", "index", "frame_index", "task_index"]
    out: dict[int, list] = {}
    for f in sorted((root / "data").glob("*/*.parquet")):
        t = pq.read_table(f, columns=cols).to_pandas()
        if episodes is not None:
            t = t[t["episode_index"].isin(episodes)]
        for ep, g in t.groupby("episode_index"):
            out.setdefault(int(ep), []).append(g)
    eps = {}
    for ep, parts in out.items():
        g = parts[0] if len(parts) == 1 else __import__("pandas").concat(parts)
        g = g.sort_values("frame_index")
        eps[ep] = {"state": np.stack(g["observation.state"].to_numpy()), "action": np.stack(g["action"].to_numpy()),
                   "index": g["index"].to_numpy(), "task": int(g["task_index"].iloc[0])}
    return eps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/libero")
    ap.add_argument("--episodes", default=None, help="json list of episode indices")
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--schema", choices=["libero", "surgvla"], default="libero")
    args = ap.parse_args()
    episodes = set(json.loads(Path(args.episodes).read_text())) if args.episodes else None
    log(f"→ reading frames from {args.root}" + (f" ({len(episodes)} episodes)" if episodes else ""))
    eps = load_frames(Path(args.root), episodes)
    states = [torch.from_numpy(e["state"]) for e in eps.values()]
    if args.schema == "surgvla":
        steps = torch.cat([(s[1:, :3] - s[:-1, :3]).norm(dim=-1) for s in states])
        space = ActionSpace(1.0, 1.0, float(torch.cat([s[:, 6] for s in states]).max()), True, "euler_xyz", "angle",
                            "states", 0.1 * float(steps[steps > 0].median()))
    else:
        space = calibrate(states, [torch.from_numpy(e["action"]) for e in eps.values()])
    log(f"✓ calibrated action space {space.to_dict()}")
    keys = ("target_pos", "target_rot6d", "mode", "gripper")
    acc = {k: [] for k in keys}
    index, episode, frame = [], [], []
    for ep, e in eps.items():
        lab = episode_labels(torch.from_numpy(e["state"]), args.horizon, space)
        for k in keys:
            acc[k].append(lab[k])
        index.append(torch.from_numpy(e["index"]).long())
        episode.append(torch.full((len(e["index"]),), ep, dtype=torch.long))
        frame.append(torch.arange(len(e["index"])))
    episodes_meta = [Episode(e["task"], len(e["index"]), True) for e in eps.values()]
    rewards, returns = episode_targets(episodes_meta, RecapConfig())
    labels = {k: torch.cat(v) for k, v in acc.items()}
    if space.actions == "states":
        acts = torch.cat([chunk_from_states(torch.from_numpy(e["state"]).float()[None], space)[0] for e in eps.values()])
    else:
        acts = torch.cat([to_model_action(torch.from_numpy(e["action"]), space) for e in eps.values()])
    labels["action_mean"], labels["action_std"] = acts.mean(0), acts.std(0)
    labels["return"] = torch.cat(returns).float()
    labels["reward"] = torch.cat(rewards).float()
    labels["task"] = torch.cat([torch.full((len(e["index"]),), e["task"], dtype=torch.long) for e in eps.values()])
    labels |= {"index": torch.cat(index), "episode": torch.cat(episode), "frame": torch.cat(frame),
               "space": space.to_dict(), "horizon": args.horizon}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(labels, args.out)
    counts = torch.bincount(labels["mode"], minlength=6).tolist()
    log(f"✓ {len(labels['index'])} frames, {len(eps)} episodes → {args.out}; mode counts {counts}")


if __name__ == "__main__":
    main()
