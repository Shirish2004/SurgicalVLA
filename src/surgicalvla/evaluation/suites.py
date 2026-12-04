from __future__ import annotations

import json
import re
from pathlib import Path

LIBERO_PLUS_AXES = {
    "camera": ("camera", "view"),
    "robot_init": ("robot", "init"),
    "language": ("language", "lang", "instruction"),
    "light": ("light",),
    "background": ("background", "texture", "table"),
    "noise": ("noise",),
    "layout": ("layout", "position", "distractor", "add"),
}


def libero_plus_axis(task_name: str, classification: dict | None = None) -> tuple[str, int | None]:
    if classification and task_name in classification:
        c = classification[task_name]
        return str(c.get("category", "unknown")).lower(), int(c["difficulty_level"]) if "difficulty_level" in c else None
    name = task_name.lower()
    level = re.search(r"(?:level|_l)(\d)", name)
    for axis, keys in LIBERO_PLUS_AXES.items():
        if any(k in name for k in keys):
            return axis, int(level.group(1)) if level else None
    return "unknown", int(level.group(1)) if level else None


def load_classification(path: str | Path | None) -> dict | None:
    if not path or not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        return {d["name"]: d for d in data if "name" in d}
    return data


def vlabench_track(task_name: str, tracks: dict[str, list[str]] | None = None) -> str:
    if tracks:
        for track, names in tracks.items():
            if task_name in names:
                return track
    return "all"


__all__ = ["LIBERO_PLUS_AXES", "libero_plus_axis", "load_classification", "vlabench_track"]
