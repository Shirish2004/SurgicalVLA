from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from surgicalvla.governor import stamp  # noqa: E402

CKPT_ROOTS = [ROOT / "outputs", ROOT / "checkpoints", ROOT / "checkpoints2"]
MANIFEST = ROOT / "analysis/latest/manifest.json"
PROTECTED = ROOT / "protected.txt"
LOG = ROOT / "analysis/gc_log.jsonl"
UNIT = re.compile(r"step_\d+")


def size(p: Path) -> int:
    r = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.stdout else 0


def manifest_paths(path: Path) -> list[Path]:
    if not path.exists():
        return []
    m = json.loads(path.read_text())
    paths = []
    for v in m.get("checkpoints", {}).values():
        paths.extend(v if isinstance(v, list) else [v])
    return [Path(p).resolve() for p in paths if p]


def protected_set(resume: str | None) -> list[Path]:
    keep = manifest_paths(MANIFEST)
    if resume:
        keep.append(Path(resume).resolve())
    if PROTECTED.exists():
        keep += [Path(x.strip()).resolve() for x in PROTECTED.read_text().splitlines() if x.strip() and not x.startswith("#")]
    return keep


def units() -> list[Path]:
    found = []
    for r in CKPT_ROOTS:
        if r.exists():
            found += [p.resolve() for p in r.resolve().rglob("step_*") if p.is_dir() and UNIT.fullmatch(p.name)]
    return sorted(set(found))


def covered(u: Path, keep: list[Path]) -> str | None:
    for k in keep:
        if u == k or k.is_relative_to(u) or u.is_relative_to(k):
            return str(k)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--resume")
    a = ap.parse_args()
    if not manifest_paths(MANIFEST):
        stamp("⚠", f"refusing to run: manifest missing or empty ({MANIFEST})")
        sys.exit(1)
    keep = protected_set(a.resume)
    roots = [r.resolve() for r in CKPT_ROOTS if r.exists()]
    total, plan = 0, []
    for u in units():
        if not any(u.is_relative_to(r) for r in roots):
            continue
        why = covered(u, keep)
        n = size(u)
        if why:
            stamp("✓", f"keep {n / 1e9:5.1f}G {u}  (protected by {why})")
            continue
        plan.append((u, n))
        total += n
        stamp("↓" if a.apply else "→", f"{'delete' if a.apply else 'would delete'} {n / 1e9:5.1f}G {u}  (not in manifest, resume or protected.txt)")
    if a.apply:
        for u, _ in plan:
            shutil.rmtree(u)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "reclaimed_bytes": total,
                                "deleted": [str(u) for u, _ in plan]}) + "\n")
    stamp("✓", f"{'reclaimed' if a.apply else 'dry run, reclaimable'} {total / 1e9:.1f}G in {len(plan)} checkpoints")


if __name__ == "__main__":
    main()
