from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

PATTERNS = [
    (r"vision_model\.encoder\.layers\.(\d+)\.", lambda m: f"vlm.vision.L{int(m[1]):02d}"),
    (r"vision_model\.", lambda m: "vlm.vision.other"),
    (r"connector\.", lambda m: "vlm.connector"),
    (r"text_model\.layers\.(\d+)\.", lambda m: f"vlm.text.L{int(m[1]):02d}"),
    (r"text_model\.", lambda m: "vlm.text.other"),
    (r"lm_expert\.layers\.(\d+)\.self_attn", lambda m: f"expert.L{int(m[1]):02d}.{'self' if int(m[1]) % 2 == 0 else 'cross'}_attn"),
    (r"lm_expert\.layers\.(\d+)\.mlp\.routed_experts\.(\d+)", lambda m: f"expert.L{int(m[1]):02d}.moe.e{m[2]}"),
    (r"lm_expert\.layers\.(\d+)\.mlp", lambda m: f"expert.L{int(m[1]):02d}.mlp_shared"),
    (r"lm_expert\.layers\.(\d+)\.", lambda m: f"expert.L{int(m[1]):02d}.norm"),
    (r"obj_projector", lambda m: "adapter.objects"),
    (r"aux_heads", lambda m: "adapter.aux_heads"),
    (r"latent", lambda m: "adapter.latent"),
]


def group(name: str) -> str:
    for pat, fn in PATTERNS:
        m = re.search(pat, name)
        if m:
            return fn(m)
    return "other." + name.split(".")[1] if "." in name else name


def aggregate(params: dict) -> dict:
    g = defaultdict(lambda: {"fisher": 0.0, "taylor": 0.0, "numel": 0})
    for n, v in params.items():
        k = group(n)
        for key in ("fisher", "taylor", "numel"):
            g[k][key] += v[key]
    for v in g.values():
        v["taylor_per_param"] = v["taylor"] / max(v["numel"], 1)
        v["fisher_per_param"] = v["fisher"] / max(v["numel"], 1)
    return dict(g)


def figure(groups: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    rows = {"vision": [k for k in groups if k.startswith("vlm.vision.L")], "text": [k for k in groups if k.startswith("vlm.text.L")],
            "expert attn": [k for k in groups if k.startswith("expert.") and k.endswith("_attn")],
            "expert ffn": sorted({k.rsplit(".", 1)[0] for k in groups if ".moe." in k or k.endswith("mlp_shared")})}
    fig, axes = plt.subplots(len(rows), 1, figsize=(6.5, 4.2))
    for ax, (label, keys) in zip(axes, rows.items(), strict=True):
        keys = sorted(keys)
        if label == "expert ffn":
            vals = [sum(v["taylor"] for k, v in groups.items() if k.startswith(base + ".moe") or k == base + ".mlp_shared")
                    / max(sum(v["numel"] for k, v in groups.items() if k.startswith(base + ".moe") or k == base + ".mlp_shared"), 1)
                    for base in keys]
        else:
            vals = [groups[k]["taylor_per_param"] for k in keys]
        ax.imshow(np.log10(np.array(vals)[None] + 1e-12), aspect="auto", cmap="viridis")
        ax.set_yticks([0], [label])
        ax.set_xticks(range(len(keys)), [k.split(".L")[-1][:7] for k in keys], rotation=90, fontsize=5)
    fig.suptitle("log10 |w·g| per parameter (first-order Taylor importance)", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("importance", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fig", type=Path)
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    d = json.loads(a.importance.read_text())
    groups = aggregate(d["params"])
    ranked = sorted(groups, key=lambda k: -groups[k]["taylor_per_param"])
    a.out.write_text(json.dumps({"steps": d["steps"], "ranked": ranked, "groups": groups}, indent=1))
    for k in ranked[: a.top]:
        v = groups[k]
        print(f"{k:28s} taylor/param {v['taylor_per_param']:.3e}  fisher/param {v['fisher_per_param']:.3e}  numel {v['numel']:,}")
    if a.fig:
        figure(groups, a.fig)


if __name__ == "__main__":
    main()
