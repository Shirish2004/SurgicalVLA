"""Label-free object orientation from one instance mask and a relative depth map.

Descriptor (``ORIENT_DIM``): ``[cos 2θ, sin 2θ, e2, headless(v3) (6), e3, conf]``.
θ and e2 come from the mask's 2-D second moments, v3 and e3 from PCA of the mask pixels
back-projected with relative depth (unit focal length, normalised image coordinates). Both
axes are headless, so the two ends of an elongated object are not distinguished, and a round
mask gets e2 ≈ 0 and therefore conf ≈ 0.
"""

from __future__ import annotations

import numpy as np

ORIENT_DIM = 11
MIN_AREA = 200
MAX_POINTS = 2048


def _pca(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centred = points - points.mean(axis=0, keepdims=True)
    vals, vecs = np.linalg.eigh(centred.T @ centred / max(len(points) - 1, 1))
    order = np.argsort(vals)[::-1]
    return np.clip(vals[order], 0, None), vecs[:, order]


def headless_np(v: np.ndarray) -> np.ndarray:
    v = v / max(float(np.linalg.norm(v)), 1e-8)
    i, j = np.triu_indices(3)
    return np.outer(v, v)[i, j]


def orientation_descriptor(mask: np.ndarray, depth: np.ndarray | None, score: float = 1.0, depth_scale: float = 1.0) -> np.ndarray:
    out = np.zeros(ORIENT_DIM, np.float32)
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return out
    area = len(xs)
    if area > MAX_POINTS:
        keep = np.linspace(0, area - 1, MAX_POINTS).astype(int)
        xs, ys = xs[keep], ys[keep]
    h, w = mask.shape
    u, v = xs / w - 0.5, ys / h - 0.5
    vals, vecs = _pca(np.stack([u, v], axis=1))
    e2 = 1.0 - vals[1] / max(vals[0], 1e-12)
    theta = np.arctan2(vecs[1, 0], vecs[0, 0])
    out[0:3] = np.cos(2 * theta), np.sin(2 * theta), e2
    if depth is not None:
        z = depth[ys, xs].astype(np.float64) * depth_scale
        vals3, vecs3 = _pca(np.stack([u * (1 + z), v * (1 + z), z], axis=1))
        out[3:9] = headless_np(vecs3[:, 0])
        out[9] = 1.0 - vals3[1] / max(vals3[0], 1e-12)
    out[10] = e2**2 * min(1.0, area / MIN_AREA) * float(score)
    return out


__all__ = ["MIN_AREA", "ORIENT_DIM", "headless_np", "orientation_descriptor"]
