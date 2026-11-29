"""Additive orientation cache next to an existing feature cache (the existing cache is never modified).

    pixi run -e dev python scripts/make_orientation_cache.py --repo-id lerobot/libero --root data/libero \
        --out pseudolabels --base-cache v3-dfd05ccb2f89 --episodes 0:3

For every input frame of every episode it re-runs the past-only object extractor with the
orientation descriptor on (``perception.orientation``), using the episode's phrase from the base
cache, and stores ``in_obj_orient (K, ORIENT_DIM)`` plus ``in_obj_pose`` (for alignment with the
base cache's candidates). The cache is named ``orient-v<version>-<hash>``; its manifest records
the base cache's config hash, so a training run that expects orientation inputs refuses any
other pairing (``aux.orient_expect``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from surgicalvla.perception.orientation import MIN_AREA, ORIENT_DIM
from surgicalvla.pseudolabels.cache import FeatureCache, config_hash, episode_list, hub_weights, take_shard

ORIENT_VERSION = 1


def orient_manifest(base: FeatureCache, input_cfg: dict) -> dict:
    lab = base.manifest.get("labeler", {})
    labeler = {"orientation": {"version": ORIENT_VERSION, "orient_dim": ORIENT_DIM, "min_area": MIN_AREA},
               "base_cache": base.manifest.get("config_hash"), "camera": lab.get("camera"),
               "input_stride": lab.get("input_stride", 1), "causal_inputs": True, "object_inputs": input_cfg}
    modules = {k: hub_weights(input_cfg[k]) for k in ("sam_id", "dino_id", "depth_id")}
    return {"labeler": labeler, "modules": modules, "config_hash": config_hash(labeler, modules)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--root", default=None)
    p.add_argument("--revision", default=None)
    p.add_argument("--out", default="pseudolabels")
    p.add_argument("--base-cache", required=True)
    p.add_argument("--episodes", default="0:")
    p.add_argument("--shard", default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    from scripts.make_pseudolabels import iter_episodes
    from surgicalvla.perception.object_inputs import ObjectInputConfig, ObjectInputExtractor

    base = FeatureCache(args.out, args.repo_id, args.base_cache)
    lab = base.manifest["labeler"]
    oi = lab.get("object_inputs", {})
    cfg = ObjectInputConfig(**{k: (tuple(v) if k == "gripper_prompts" else v) for k, v in oi.items()
                               if k in ObjectInputConfig.__dataclass_fields__})
    man = orient_manifest(base, cfg.as_dict())
    cache = FeatureCache(args.out, args.repo_id, f"orient-v{ORIENT_VERSION}-{man['config_hash'][:12]}", manifest=man, shard_episodes=4)
    meta = LeRobotDatasetMetadata(args.repo_id, root=args.root, revision=args.revision)
    todo = [e for e in take_shard(episode_list(args.episodes, meta.total_episodes), args.shard)
            if not cache.done(e) and base.read(e) is not None]
    print(f"{len(todo)} episodes to label into {cache.dir}", flush=True)
    if not todo:
        return
    extractor = ObjectInputExtractor(cfg, device=args.device)
    lengths = {int(e): int(meta.episodes[int(e)]["length"]) for e in todo}
    args.camera = lab["camera"]
    stride = int(lab.get("input_stride", 1))
    try:
        for ep, frames, _state, _action, _task in iter_episodes(args, todo, lengths):
            t0 = time.time()
            phrase = base.read(ep)["ep.phrase"]
            idx = np.arange(0, len(frames), stride)
            out = extractor(frames[idx], phrase, orientation=True)
            cache.add({"episode": int(ep), "phrase": phrase},
                      {"frame": idx.astype(np.int32), "has_input": np.ones(len(idx), bool),
                       "in_obj_orient": out["obj_orient"], "in_obj_pose": out["obj_pose"], "in_obj_valid": out["obj_valid"]})
            print(f"episode {ep}: {len(idx)} frames in {time.time() - t0:.1f}s", flush=True)
    finally:
        cache.flush()


if __name__ == "__main__":
    main()
