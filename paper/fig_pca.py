from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = Path(os.environ.get("SVLA_XAI_DIR", ROOT.parent / "analysis/xai"))
OUT = Path(os.environ.get("SVLA_PCA_FIG", ROOT / "figures/pca.pdf"))
MODELS = {"smolvla": "SmolVLA", "surgicalvla": "SurgicalVLA"}
TAGS = {"smolvla": "Smol", "surgicalvla": "Surg"}
FEATS = {"ctx": "Ctx", "expert": "Exp"}
K = 16
FOLDS = 5
BOOT = 2000
PHASES = ["approach", "grasp", "transport", "release"]
OKABE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
SHOW_TASKS = (8, 3)


def standardise(tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    return (tr - mu) / sd, (te - mu) / sd


def pca_fit(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mu = x.mean(0)
    _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
    return mu, vt[:k]


def ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    xb = np.c_[x, np.ones(len(x))]
    return np.linalg.solve(xb.T @ xb + alpha * np.eye(xb.shape[1]), xb.T @ y)


def folds(groups: np.ndarray) -> list[np.ndarray]:
    eps = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(eps)
    return [np.isin(groups, part) for part in np.array_split(eps, FOLDS)]


def probe(x: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str) -> np.ndarray:
    out = np.zeros(len(y)) if kind == "cls" else np.zeros_like(y, dtype=float)
    classes = np.unique(y) if kind == "cls" else None
    for te in folds(groups):
        tr = ~te
        a, b = standardise(x[tr], x[te])
        mu, v = pca_fit(a, min(K, a.shape[1], tr.sum() - 1))
        za, zb = (a - mu) @ v.T, (b - mu) @ v.T
        if kind == "cls":
            w = ridge(za, (y[tr, None] == classes[None]).astype(float))
            out[te] = (classes[np.argmax(np.c_[zb, np.ones(len(zb))] @ w, 1)] == y[te]).astype(float)
        else:
            out[te] = np.c_[zb, np.ones(len(zb))] @ ridge(za, y[tr])
    return out


def r2(pred: np.ndarray, y: np.ndarray) -> float:
    return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def boot(groups: np.ndarray, stat, seed: int = 0) -> tuple[float, float]:
    eps = np.unique(groups)
    idx = {e: np.flatnonzero(groups == e) for e in eps}
    rng = np.random.default_rng(seed)
    vals = [stat(np.concatenate([idx[e] for e in rng.choice(eps, len(eps))])) for _ in range(BOOT)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def silhouette(z: np.ndarray, lab: np.ndarray) -> float:
    d = np.sqrt(((z[:, None] - z[None]) ** 2).sum(-1))
    s = []
    for i in range(len(z)):
        same = lab == lab[i]
        same[i] = False
        if not same.any():
            continue
        a = d[i, same].mean()
        b = min(d[i, lab == c].mean() for c in np.unique(lab) if c != lab[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def cka(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(0), y - y.mean(0)
    return float(np.linalg.norm(x.T @ y) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def analyse(data: dict) -> dict:
    s, o = data["smolvla"], data["surgicalvla"]
    assert np.array_equal(s["ep"], o["ep"]) and np.array_equal(s["frame"], o["frame"]), "probe frames differ"
    g = s["ep"]
    shuffled = np.random.default_rng(1).permutation(len(g))
    res: dict = {"n_frames": int(len(g)), "n_episodes": int(len(np.unique(g))), "k": K}
    for f in FEATS:
        xs, xo = s[f].astype(np.float64), o[f].astype(np.float64)
        for target, kind in (("phase", "cls"), ("task", "cls"), ("offset", "reg")):
            y = s[target]
            cs, co = probe(xs, y, g, kind), probe(xo, y, g, kind)
            if kind == "cls":
                ctrl = probe(xo, y[shuffled], g, kind).mean()
                row = {"smolvla": cs.mean(), "surgicalvla": co.mean(), "shuffled": ctrl,
                       "ci_smolvla": boot(g, lambda i: cs[i].mean()), "ci_surgicalvla": boot(g, lambda i: co[i].mean()),
                       "ci_diff": boot(g, lambda i: co[i].mean() - cs[i].mean())}
            else:
                ctrl = r2(probe(xo, y[shuffled], g, kind), y)
                row = {"smolvla": r2(cs, y), "surgicalvla": r2(co, y), "shuffled": ctrl,
                       "ci_smolvla": boot(g, lambda i: r2(cs[i], y[i])), "ci_surgicalvla": boot(g, lambda i: r2(co[i], y[i])),
                       "ci_diff": boot(g, lambda i: r2(co[i], y[i]) - r2(cs[i], y[i]))}
            res[f"{f}/{target}"] = row
        zs = [(x - x.mean(0)) / (x.std(0) + 1e-6) for x in (xs, xo)]
        res[f"{f}/silhouette_phase"] = {m: silhouette(((z - z.mean(0)) @ pca_fit(z, K)[1].T), s["phase"])
                                        for m, z in zip(MODELS, zs)}
        res[f"{f}/cka"] = cka(xs, xo)
        res[f"{f}/scree"] = {m: (np.linalg.svd(z - z.mean(0), compute_uv=False)[:10] ** 2
                                 / (np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2).sum()).tolist()
                             for m, z in zip(MODELS, zs)}
    return res


def write_macros(res: dict, stub: bool = False) -> None:
    lines = [f"\\newcommand{{\\npcaFrames}}{{{res['n_frames']}}}", f"\\newcommand{{\\npcaEps}}{{{res['n_episodes']}}}",
             f"\\newcommand{{\\npcaK}}{{{res['k']}}}"]
    for f, ftag in FEATS.items():
        for target in ("phase", "task", "offset"):
            r = res[f"{f}/{target}"]
            cls = target != "offset"
            fmt = (lambda v: f"{100 * v:.1f}") if cls else (lambda v: f"{v:.2f}")
            dfmt = (lambda v: f"{100 * v:+.1f}") if cls else (lambda v: f"{v:+.2f}")
            t = target.capitalize()
            for m, tag in TAGS.items():
                lines += [f"\\newcommand{{\\npca{tag}{ftag}{t}}}{{{fmt(r[m])}}}",
                          f"\\newcommand{{\\npca{tag}{ftag}{t}Lo}}{{{fmt(r['ci_' + m][0])}}}",
                          f"\\newcommand{{\\npca{tag}{ftag}{t}Hi}}{{{fmt(r['ci_' + m][1])}}}"]
            lines += [f"\\newcommand{{\\npcaShuf{ftag}{t}}}{{{fmt(r['shuffled'])}}}",
                      f"\\newcommand{{\\npcaDiff{ftag}{t}}}{{{dfmt(r['surgicalvla'] - r['smolvla'])}}}",
                      f"\\newcommand{{\\npcaDiff{ftag}{t}Lo}}{{{dfmt(r['ci_diff'][0])}}}",
                      f"\\newcommand{{\\npcaDiff{ftag}{t}Hi}}{{{dfmt(r['ci_diff'][1])}}}",
                      f"\\newcommand{{\\epca{ftag}{t}}}{{{'higher' if r['ci_diff'][0] > 0 else 'lower' if r['ci_diff'][1] < 0 else 'not separable'}}}"]
        for m, tag in TAGS.items():
            lines.append(f"\\newcommand{{\\npca{tag}{ftag}Sil}}{{{res[f + '/silhouette_phase'][m]:.2f}}}")
            lines.append(f"\\newcommand{{\\npca{tag}{ftag}TopThree}}{{{100 * sum(res[f + '/scree'][m][:3]):.0f}}}")
        lines.append(f"\\newcommand{{\\npca{ftag}Cka}}{{{res[f + '/cka']:.2f}}}")
    if stub:
        lines = [l[: l.rindex("{")] + "{--}" for l in lines]
    Path(os.environ.get("SVLA_PCA_TEX", ROOT / "pca_numbers.tex")).write_text("% generated by paper/fig_pca.py from analysis/xai -- do not edit\n"
                                          + "\n".join(lines) + "\n")


def write_stub() -> None:
    row = {"smolvla": np.nan, "surgicalvla": np.nan, "shuffled": np.nan, "ci_smolvla": (np.nan, np.nan),
           "ci_surgicalvla": (np.nan, np.nan), "ci_diff": (np.nan, np.nan)}
    res = {"n_frames": "--", "n_episodes": "--", "k": K}
    for f in FEATS:
        res.update({f"{f}/{t}": row for t in ("phase", "task", "offset")})
        res[f"{f}/silhouette_phase"] = {m: np.nan for m in MODELS}
        res[f"{f}/scree"] = {m: [np.nan] * 10 for m in MODELS}
        res[f"{f}/cka"] = np.nan
    write_macros(res, stub=True)


def patch_rgb(d: dict, row: int, fit: tuple) -> np.ndarray:
    mu, v, lo, hi = fit
    z = (d["patch_out"][row].astype(np.float32) - mu) @ v.T
    return np.clip((z - lo) / (hi - lo), 0, 1).reshape(8, 8, 3)


def figure(data: dict, res: dict) -> None:
    s, o = data["smolvla"], data["surgicalvla"]
    picks = []
    for t in SHOW_TASKS:
        rows = np.flatnonzero((s["task"] == t) & (s["phase"] == 0))
        if len(rows):
            picks.append(int(rows[len(rows) // 2]))
    fits = {}
    for m, d in data.items():
        flat = d["patch_out"].reshape(-1, d["patch_out"].shape[-1]).astype(np.float32)
        mu, v = pca_fit(flat, 3)
        z = (flat - mu) @ v.T
        fits[m] = (mu, v, np.percentile(z, 1, 0), np.percentile(z, 99, 0))
    plt.rcParams.update({"font.size": 6, "font.family": "serif", "pdf.fonttype": 42, "axes.linewidth": 0.4})
    fig = plt.figure(figsize=(3.4, 0.68 * len(picks) + 1.15))
    gs = fig.add_gridspec(len(picks) + 1, 5, height_ratios=[1] * len(picks) + [1.6], hspace=0.3, wspace=0.05)
    titles = ["frame", "SmolVLA PCs", "ours PCs", "SmolVLA attn.", "ours attn."]
    for i, r in enumerate(picks):
        img = s["image"][r]
        for j in range(5):
            ax = fig.add_subplot(gs[i, j])
            if j == 0:
                ax.imshow(img)
            elif j in (1, 2):
                ax.imshow(patch_rgb(data[["smolvla", "surgicalvla"][j - 1]], r, fits[["smolvla", "surgicalvla"][j - 1]]),
                          interpolation="nearest")
            else:
                a = data[["smolvla", "surgicalvla"][j - 3]]["attn"][r].reshape(8, 8)
                ax.imshow(img.mean(-1), cmap="gray")
                ax.imshow(a / max(a.max(), 1e-9), cmap="magma", alpha=0.65, interpolation="bilinear",
                          extent=(-0.5, img.shape[1] - 0.5, img.shape[0] - 0.5, -0.5))
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j], fontsize=5.5, pad=2)
            if j == 0:
                ax.set_ylabel(f"task {int(s['task'][r])}", fontsize=5.5, labelpad=1)
    sub = gs[len(picks), :].subgridspec(1, 3, wspace=0.35, width_ratios=[1, 1, 0.9])
    for j, (m, d) in enumerate(data.items()):
        ax = fig.add_subplot(sub[0, j])
        x = d["expert"].astype(np.float64)
        z = (x - x.mean(0)) / (x.std(0) + 1e-6)
        mu, v = pca_fit(z, 2)
        p = (z - mu) @ v.T
        for ph in range(4):
            k = d["phase"] == ph
            ax.scatter(p[k, 0], p[k, 1], s=1.5, color=OKABE[ph], linewidths=0, label=PHASES[ph])
        ax.set_title(f"{MODELS[m]} expert", fontsize=5.5, pad=2)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_xlabel("PC1", labelpad=1)
        ax.set_ylabel("PC2", labelpad=1)
    ax = fig.add_subplot(sub[0, 2])
    for m, ls in (("smolvla", "--"), ("surgicalvla", "-")):
        ax.plot(range(1, 11), np.cumsum(res["expert/scree"][m]), ls, color="k", lw=0.7, label=MODELS[m])
    ax.set_xlabel("PCs", labelpad=1)
    ax.set_ylabel("cum. variance", labelpad=1)
    ax.set_ylim(0, 1)
    ax.tick_params(length=1.5, pad=1, labelsize=5)
    ax.legend(fontsize=4.5, frameon=False, loc="lower right", handlelength=1.5)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=2.5, color=c) for c in OKABE]
    fig.legend(handles, PHASES, loc="lower center", ncol=4, frameon=False, fontsize=5.5, bbox_to_anchor=(0.5, -0.01),
               handletextpad=0.1, columnspacing=0.8)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    print(f"wrote {OUT}")


def main() -> None:
    data = {m: dict(np.load(SRC / f"features_{m}.npz")) for m in MODELS if (SRC / f"features_{m}.npz").exists()}
    if len(data) < 2:
        write_stub()
        print("features missing: wrote placeholder macros")
        return
    res = analyse(data)
    (SRC / "pca_metrics.json").write_text(json.dumps(res, indent=1))
    write_macros(res)
    figure(data, res)
    for k, v in res.items():
        if isinstance(v, dict) and "smolvla" in v and not isinstance(v["smolvla"], list):
            print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
