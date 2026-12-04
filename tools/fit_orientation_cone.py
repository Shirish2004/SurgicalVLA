from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from surgicalvla.evaluation.trajectory import axis_angle_to_matrix  # noqa: E402
from surgicalvla.pseudolabels.demo_targets import load_trajectories  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--episodes", default=None)
    ap.add_argument("--quantile", type=float, default=0.995)
    ap.add_argument("--margin-deg", type=float, default=5.0)
    ap.add_argument("--rot-slice", type=int, nargs=2, default=[3, 6])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    traj = load_trajectories(a.root, ROOT / "pseudolabels/.demo" / Path(a.root).name)
    if a.episodes:
        keep = set(json.loads(Path(a.episodes).read_text()))
        traj = {e: v for e, v in traj.items() if e in keep}
    st = np.concatenate([s for s, _ in traj.values()])
    rot = axis_angle_to_matrix(st[:, a.rot_slice[0]:a.rot_slice[1]])
    z = rot[:, :, 2]
    axis = z.mean(0)
    axis /= np.linalg.norm(axis)
    ang = np.degrees(np.arccos(np.clip(z @ axis, -1, 1)))
    cone = float(np.quantile(ang, a.quantile)) + a.margin_deg
    out = {"axis": axis.tolist(), "cone_deg": cone, "quantile": a.quantile, "margin_deg": a.margin_deg,
           "frames": int(len(st)), "episodes": len(traj), "max_deg": float(ang.max()), "p50_deg": float(np.median(ang))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"✓ cone {cone:.1f}° (p{a.quantile * 100:g} + {a.margin_deg}°) over {len(st)} frames → {a.out}")


if __name__ == "__main__":
    main()
