"""Per-task success of the released SmolVLA checkpoint and the full model on LIBERO-Spatial, all ten tasks, sorted by the paired gain.

    pixi run -e dev python paper/fig_per_task.py   # reads paper/per_task.json (make_main_numbers.py)

Writes paper/figures/per_task.pdf with metadata stripped. Without per_task.json it does nothing, and
main.tex leaves the figure out (it checks for the file).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
SRC, OUT = ROOT / "per_task.json", ROOT / "figures/per_task.pdf"
# where the bowl starts, which is all that differs between the LIBERO-Spatial instructions
WHERE = {0: "between plate & ramekin", 1: "next to ramekin", 2: "table centre", 3: "on cookie box",
         4: "in top drawer", 5: "on ramekin", 6: "next to cookie box", 7: "on stove", 8: "next to plate",
         9: "on wooden cabinet"}
BLUE, ORANGE = "#0072B2", "#E69F00"  # Okabe-Ito, as in the architecture figure


def main() -> None:
    if not SRC.exists():
        print(f"{SRC} missing: run make_main_numbers.py after the 30k evaluations")
        return
    rate = json.loads(SRC.read_text())
    tasks = sorted(rate["base"], key=lambda t: rate["full"][t] - rate["base"][t])
    y = range(len(tasks))
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.4, 1.85))
    for i, t in enumerate(tasks):
        b, f = rate["base"][t], rate["full"][t]
        ax.plot([b, f], [i, i], color="0.75", lw=1.2, zorder=1)
    ax.scatter([rate["base"][t] for t in tasks], y, s=14, color=ORANGE, marker="s", label="SmolVLA, released", zorder=2)
    ax.scatter([rate["full"][t] for t in tasks], y, s=16, color=BLUE, marker="o", label="SurgicalVLA", zorder=3)
    ax.set_yticks(list(y), [WHERE[int(t.split(":")[-1])] for t in tasks])
    ax.set_xlabel("success (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", lw=0.3, color="0.85")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, handletextpad=0.2)
    fig.tight_layout(pad=0.2)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
