from __future__ import annotations

import csv
import json
from pathlib import Path


def _fmt(v, digits: int = 1) -> str:
    if v is None:
        return "--"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _tex(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%")


def pm(summary: dict, digits: int = 1) -> str:
    if not summary or summary.get("mean") is None:
        return "--"
    return f"{summary['mean']:.{digits}f} $\\pm$ {summary['std']:.{digits}f}"


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k), 4) if isinstance(r.get(k), float) else r.get(k) for k in keys})


def latex_table(rows: list[dict], columns: list[tuple[str, str]], caption: str, label: str, digits: int = 1) -> str:
    head = " & ".join(h for _, h in columns)
    body = "\n".join(" & ".join(_tex(_fmt(r.get(k), digits)) for k, _ in columns) + r" \\" for r in rows)
    spec = "l" + "c" * (len(columns) - 1)
    return (f"\\begin{{table}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


__all__ = ["latex_table", "pm", "write_csv", "write_json"]
