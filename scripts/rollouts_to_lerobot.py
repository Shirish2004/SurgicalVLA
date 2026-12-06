from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rollout_files(dirs: list[Path]) -> list[tuple[Path, Path]]:
    pairs = []
    for d in dirs:
        for traj in sorted(d.rglob("trajectories/r*.npz")):
            frames = traj.with_name("f" + traj.name[1:])
            if frames.exists():
                pairs.append((traj, frames))
    return pairs


def successful_episodes(traj: Path, frames: Path, keymap: dict[str, str]):
    t = np.load(traj)
    f = np.load(frames, allow_pickle=False)
    tasks = [str(x) for x in f["tasks"]] if "tasks" in f.files else []
    for i, ok in enumerate(t["success"]):
        n = int(t["lengths"][i])
        if not bool(ok) or n < 2 or "action" not in t.files:
            continue
        cams = {dst: f[src][i, :n] for src, dst in keymap.items() if src in f.files}
        if len(cams) != len(keymap):
            continue
        yield {"state": t["state"][i, :n], "action": t["action"][i, :n], "cams": cams,
               "task": tasks[i] if i < len(tasks) else ""}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-id", default="local/libero_self_rollouts")
    ap.add_argument("--template", default="lerobot/libero")
    ap.add_argument("--keymap", default='{"camera1": "observation.images.image", "camera2": "observation.images.image2"}')
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-episodes", type=int, default=0)
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    keymap = json.loads(args.keymap)
    template = LeRobotDatasetMetadata(args.template)
    keep = {"observation.state", "action", *keymap.values()}
    features = {k: dict(v) for k, v in template.features.items() if k in keep}
    for k in keymap.values():
        features[k] = {**features[k], "dtype": "image"}
        features[k].pop("info", None)
    ds = LeRobotDataset.create(args.repo_id, fps=args.fps, features=features, root=args.out, use_videos=False)
    count, frames_total = 0, 0
    for traj, frames in rollout_files([Path(p) for p in args.rollouts]):
        for ep in successful_episodes(traj, frames, keymap):
            for t in range(len(ep["action"])):
                frame = {"observation.state": ep["state"][t].astype(np.float32),
                         "action": ep["action"][t].astype(np.float32), "task": ep["task"]}
                frame.update({k: v[t] for k, v in ep["cams"].items()})
                ds.add_frame(frame)
            ds.save_episode()
            count += 1
            frames_total += len(ep["action"])
            if args.max_episodes and count >= args.max_episodes:
                break
        if args.max_episodes and count >= args.max_episodes:
            break
    ds.finalize()
    print(f"✓ {count} successful episodes, {frames_total} frames → {args.out}", flush=True)


if __name__ == "__main__":
    main()
