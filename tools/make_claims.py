from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SOURCES = {"main_numbers.tex": "make_main_numbers.py", "pca_numbers.tex": "fig_pca.py"}
STATUS = [
    ("Full model vs released SmolVLA, horizon 50, 1,500 paired episodes", "VERIFIED", ["nRelVsFullD"]),
    ("Re-trained SmolVLA control vs released SmolVLA", "VERIFIED", ["nRelVsBaseD"]),
    ("Full model vs re-trained control", "VERIFIED", ["nFullD"]),
    ("Test-time probes, one training seed", "VERIFIED", ["nPZeroD", "nPShufD", "nPPlanD", "nPOriD", "nPLatD", "nPRandD"]),
    ("Earlier configuration probes, local simulator", "VERIFIED", ["nVoneZeroD"]),
    ("Horizon 10 vs 50, matched across models, canonical simulator", "RUNNING", ["nHorFullTenSucc", "nHorRelTenSucc", "nHorBaseTenSucc", "nHorFullFiftySucc", "nHorFinalTenSucc"]),
    ("Linear probes on principal components of policy features", "VERIFIED", ["npcaSmolExpPhase", "npcaSurgExpPhase"]),
    ("H002/H005 unfreezing at 1,000 steps (bf16 weights, invalid)", "VERIFIED", ["nBfDecFrac", "nBfSigFrac"]),
    ("Architecture changes F2-F10", "PLANNED", []),
]
STRUCTURAL = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "16", "20", "25", "32", "48", "50",
              "64", "100", "128", "200", "256", "360", "384", "432", "500", "512", "720", "960", "1000", "2000", "3000",
              "7001", "7002", "7003", "7004", "7005", "1,000", "1,500", "0.1", "0.02", "0.01", "0.3", "0.75", "0.88",
              "0.999", "0.001", "1.5", "2027", "450", "5,000", "3,000", "1e-4", "2e-5", "95", "150", "14", "6", "0.2", "3.3", "0.45"}


def macros(path: Path) -> dict[str, str]:
    out = {}
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{([^{}]*)\}", path.read_text()):
        out[m[1]] = m[2]
    return out


def literals(tex: str) -> list[tuple[int, str]]:
    body = tex.split(r"\begin{document}", 1)[-1]
    body = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", lambda m: "\n" * m[0].count("\n"), body, flags=re.S)
    start = tex[: len(tex) - len(body)].count("\n")
    found = []
    for i, line in enumerate(body.splitlines(), start + 1):
        line = re.sub(r"(?<!\\)%.*", "", line)
        line = re.sub(r"\\(cite|ref|label|eqref|includegraphics|input)\{[^}]*\}|\[[^\]]*\]\{figures/[^}]*\}", "", line)
        line = re.sub(r"arXiv:\S+|\$[^$]*\$", "", line)
        for m in re.finditer(r"(?<![\w\\.])(\d[\d,]*(?:\.\d+)?)(?=\s*(\\%|\\,|\s|points|pp|$|[.;:)\]]))", line):
            v = m[1].rstrip(",.")
            if v and v not in STRUCTURAL:
                found.append((i, v))
    return found


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tex", default=str(PAPER / "main.tex"))
    p.add_argument("--no-regen", action="store_true")
    a = p.parse_args()
    if not a.no_regen:
        for tex, script in SOURCES.items():
            if (PAPER / script).exists():
                subprocess.run([sys.executable, str(PAPER / script)], cwd=ROOT, check=False)
    values = {}
    for tex in SOURCES:
        if (PAPER / tex).exists():
            values.update({k: {"value": v, "source": tex} for k, v in macros(PAPER / tex).items()})
    claims = []
    for text, status, keys in STATUS:
        present = [k for k in keys if k in values and values[k]["value"] != "--"]
        if status == "VERIFIED" and keys and len(present) < len(keys):
            status = "RUNNING" if present else "PLANNED"
        if status == "RUNNING" and keys and len(present) == len(keys):
            status = "VERIFIED"
        claims.append({"claim": text, "status": status, "values": {k: values[k]["value"] for k in present}})
    out = {"generated": datetime.now().isoformat(timespec="seconds"), "claims": claims, "numbers": values}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/claims.json").write_text(json.dumps(out, indent=1))
    tex = Path(a.tex).read_text()
    allowed = {v["value"] for v in values.values()}
    bad = [(i, v) for i, v in literals(tex) if v not in allowed]
    for i, v in bad:
        print(f"⚠ {Path(a.tex).name}:{i} hand-typed number {v}")
    used = set(re.findall(r"\\(n[A-Z][A-Za-z]*|npca[A-Za-z]+|v[A-Z][A-Za-z]*|e[A-Z][A-Za-z]*)", tex))
    local = set(re.findall(r"\\(?:newcommand|def)\{?\\(\w+)", tex))
    missing = sorted(u for u in used if u not in values and u not in local and not u.startswith("vspace"))
    for u in missing:
        print(f"⚠ macro \\{u} not produced by any generator")
    print(f"✓ results/claims.json: {len(values)} numbers, " + ", ".join(f"{c['status']}: {c['claim'][:40]}" for c in claims))
    sys.exit(1 if bad or missing else 0)


if __name__ == "__main__":
    main()
