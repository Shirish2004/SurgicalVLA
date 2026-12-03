from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "outputs/libero_spatial/full_25k/seed0/checkpoints/step_25000/model.safetensors"
GROUPS = {"decoder_l0_3": [f"text_model.layers.{i}." for i in range(4)],
          "siglip_l3_6": [f"vision_model.encoder.layers.{i}." for i in range(3, 7)],
          "expert": ["lm_expert"]}
LRS = [2e-5, 1e-4]


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else CKPT
    f = path.open("rb")
    n = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(n))
    off = 8 + n

    def tensor(k: str) -> np.ndarray:
        s, e = head[k]["data_offsets"]
        f.seek(off + s)
        return (np.frombuffer(f.read(e - s), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

    out = {"checkpoint": str(path.relative_to(ROOT)), "groups": {}}
    for name, pats in GROUPS.items():
        w = np.abs(np.concatenate([tensor(k) for k, v in head.items()
                                   if k != "__metadata__" and v["dtype"] == "BF16" and any(p in k for p in pats)]))
        w = w[w > 0]
        half_ulp = 2.0 ** (np.floor(np.log2(w)) - 8)
        out["groups"][name] = {"n": int(w.size), **{f"lost_at_{lr:g}": float(np.mean(lr < half_ulp)) for lr in LRS}}
        print(f"✓ {name}: {out['groups'][name]}")
    dst = ROOT / "analysis/precision_audit.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"✓ wrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
