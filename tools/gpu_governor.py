from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from surgicalvla.governor import GpuGovernor, governor, stamp, throttle  # noqa: E402,F401


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--log", type=Path)
    a = ap.parse_args()
    g = GpuGovernor()
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        time.sleep(1)
        s = g.stats()
        line = stamp("→", f"util {s['gov/util_mean']:.0f}% mem {s['gov/mem_mean']:.0f}% sleep {s['gov/sleep_s']:.2f}s")
        if a.log:
            with a.log.open("a") as f:
                f.write(line + "\n")
    s = g.close()
    stamp("✓" if s["gov/max_streak"] <= 3 else "⚠", json.dumps(s))


if __name__ == "__main__":
    main()
