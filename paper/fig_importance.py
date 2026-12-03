from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "analysis/iter01/importance_groups.json"
OUT = ROOT / "figures/importance.pdf"


def per_param(groups: dict, pattern: str, n: int) -> np.ndarray:
    taylor, numel = np.zeros(n), np.zeros(n)
    for k, v in groups.items():
        m = re.fullmatch(pattern, k)
        if m:
            i = int(m[1])
            taylor[i] += v["taylor"]
            numel[i] += v["numel"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(numel > 0, taylor / numel, np.nan)


def main() -> None:
    if not SRC.exists():
        print(f"{SRC} missing")
        return
    g = json.loads(SRC.read_text())["groups"]
    rows = [("SigLIP", per_param(g, r"vlm\.vision\.L(\d+)", 12)),
            ("VLM decoder", per_param(g, r"vlm\.text\.L(\d+)", 16)),
            ("expert attn", per_param(g, r"expert\.L(\d+)\.(?:self|cross)_attn", 16)),
            ("expert FFN", per_param(g, r"expert\.L(\d+)\.(?:moe\.e\d+|mlp_shared)", 16))]
    data = np.full((len(rows), 16), np.nan)
    for i, (_, v) in enumerate(rows):
        data[i, : len(v)] = np.log10(v)
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42, "axes.linewidth": 0.5})
    fig, ax = plt.subplots(figsize=(3.4, 1.1))
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("#dddddd")
    im = ax.imshow(np.ma.masked_invalid(data), aspect="auto", cmap=cmap)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xticks(range(0, 16, 3), [str(i) for i in range(0, 16, 3)])
    ax.set_xlabel("layer")
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(r"$\log_{10}|w\cdot g|$", fontsize=6)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
