from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from surgicalvla.governor import stamp  # noqa: E402

VOLUMES = ["/", "/media/protomate/Volume", "/media/protomate/Seagate"]
DIRS = {
    "hf_cache": Path.home() / ".cache/huggingface",
    "wandb_cache": Path.home() / ".cache/wandb",
    "wandb_runs": ROOT / "wandb",
    "outputs": ROOT / "outputs",
    "checkpoints": ROOT / "checkpoints",
    "checkpoints2": ROOT / "checkpoints2",
    "results": ROOT / "results",
}
MIN_FREE = 0.10


def du(path: Path) -> int | None:
    if not path.exists():
        return None
    r = subprocess.run(["du", "-sbL", str(path)], capture_output=True, text=True, timeout=600)
    return int(r.stdout.split()[0]) if r.stdout else None


def gb(n: int | None) -> str:
    return "--" if n is None else f"{n / 1e9:.1f}G"


def report(sizes: bool = True) -> dict:
    out = {"time": datetime.now().isoformat(timespec="seconds"), "volumes": {}, "dirs": {}}
    for v in VOLUMES:
        if not Path(v).exists():
            continue
        t, u, f = shutil.disk_usage(v)
        ok = f / t >= MIN_FREE
        out["volumes"][v] = {"total": t, "used": u, "free": f, "free_frac": f / t, "ok": ok,
                             "to_reclaim": max(0, int(MIN_FREE * t - f))}
        stamp("✓" if ok else "⚠", f"{v}: free {gb(f)} of {gb(t)} ({100 * f / t:.1f}%)"
              + ("" if ok else f", reclaim {gb(int(MIN_FREE * t - f))} to reach 10%"))
    if sizes:
        for k, p in DIRS.items():
            n = du(p)
            out["dirs"][k] = {"path": str(p.resolve()) if p.exists() else str(p), "bytes": n}
            stamp("→", f"{k}: {gb(n)} {p}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sizes", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/storage_budget.json")
    a = ap.parse_args()
    r = report(not a.no_sizes)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
