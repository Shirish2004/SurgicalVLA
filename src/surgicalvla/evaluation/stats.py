from __future__ import annotations

import math

import numpy as np

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       15: 2.131, 20: 2.086, 30: 2.042}


def t_quantile(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in T95:
        return T95[df]
    keys = sorted(T95)
    if df > keys[-1]:
        return 1.96 + 2.4 / df
    hi = next(k for k in keys if k > df)
    lo = max(k for k in keys if k < df)
    return T95[lo] + (T95[hi] - T95[lo]) * (df - lo) / (hi - lo)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(values) -> dict:
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    n = int(x.size)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95": [None, None]}
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if n > 1 else 0.0
    half = t_quantile(n - 1) * std / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "std": std, "ci95": [mean - half, mean + half] if n > 1 else [None, None]}


def bootstrap_ci(groups: list[np.ndarray], n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    g = [np.asarray(a, dtype=float) for a in groups if len(a)]
    if not g:
        return float("nan"), float("nan")
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(g), len(g))
        means[b] = np.concatenate([rng.choice(g[i], len(g[i])) for i in pick]).mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def success_summary(successes: list[bool], seed_groups: list[list[bool]] | None = None) -> dict:
    k, n = int(sum(successes)), len(successes)
    out = {"n": n, "k": k, "sr": 100.0 * k / n if n else None,
           "wilson95": [100 * v for v in wilson(k, n)]}
    if seed_groups and len(seed_groups) > 1:
        per = [100.0 * sum(s) / len(s) for s in seed_groups if s]
        out["per_seed"] = per
        out["seed_summary"] = summarize(per)
    return out


__all__ = ["bootstrap_ci", "success_summary", "summarize", "t_quantile", "wilson"]
