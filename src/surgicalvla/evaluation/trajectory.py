from __future__ import annotations

import math

import numpy as np


def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    aa = np.asarray(aa, dtype=float)
    ang = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = aa / np.maximum(ang, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*aa.shape[:-1], 3, 3)
    s, c = np.sin(ang)[..., None], np.cos(ang)[..., None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def geodesic_deg(r_a: np.ndarray, r_b: np.ndarray) -> np.ndarray:
    tr = np.einsum("...ji,...ji->...", r_a, r_b)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1.0, 1.0)))


def mean_squared_jerk(pos: np.ndarray, dt: float) -> float:
    pos = np.asarray(pos, dtype=float)
    if len(pos) < 4:
        return float("nan")
    j = np.diff(pos, n=3, axis=0) / dt ** 3
    return float(np.mean(np.sum(j * j, axis=-1)))


def dimensionless_jerk(pos: np.ndarray, dt: float) -> float:
    pos = np.asarray(pos, dtype=float)
    if len(pos) < 4:
        return float("nan")
    dur = dt * (len(pos) - 1)
    path = float(np.linalg.norm(np.diff(pos, axis=0), axis=-1).sum())
    if path <= 1e-9:
        return float("nan")
    j = np.diff(pos, n=3, axis=0) / dt ** 3
    return float(np.sum(np.sum(j * j, axis=-1)) * dt * dur ** 5 / path ** 2)


def sparc(speed: np.ndarray, fs: float, pad_level: int = 4, fc: float = 10.0, amp_th: float = 0.05) -> float:
    v = np.asarray(speed, dtype=float)
    if len(v) < 4 or np.max(np.abs(v)) <= 1e-12:
        return float("nan")
    nfft = int(2 ** (math.ceil(math.log2(len(v))) + pad_level))
    f = np.arange(0, fs, fs / nfft)
    mag = np.abs(np.fft.fft(v, nfft))
    mag = mag / max(mag.max(), 1e-12)
    sel = np.nonzero(f <= fc)[0]
    f, mag = f[sel], mag[sel]
    above = np.nonzero(mag >= amp_th)[0]
    lo, hi = above[0], above[-1] + 1
    f, mag = f[lo:hi], mag[lo:hi]
    if len(f) < 2:
        return 0.0
    df = np.diff(f) / (f[-1] - f[0])
    dm = np.diff(mag)
    return float(-np.sum(np.sqrt(df ** 2 + dm ** 2)))


def path_metrics(pos: np.ndarray) -> dict:
    pos = np.asarray(pos, dtype=float)
    if len(pos) < 2:
        return {"path_length_m": float("nan"), "straightness": float("nan")}
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=-1)
    length = float(seg.sum())
    net = float(np.linalg.norm(pos[-1] - pos[0]))
    return {"path_length_m": length, "straightness": net / length if length > 1e-9 else float("nan")}


def orientation_violation(rot: np.ndarray, axis: np.ndarray, cone_deg: float) -> dict:
    z = rot[..., :, 2]
    a = np.asarray(axis, dtype=float)
    a = a / max(np.linalg.norm(a), 1e-12)
    ang = np.degrees(np.arccos(np.clip(z @ a, -1.0, 1.0)))
    over = np.maximum(ang - cone_deg, 0.0)
    return {"obv_step_rate": float(np.mean(over > 0)) if len(over) else float("nan"),
            "obv_episode": bool(np.any(over > 0)), "obv_max_deg": float(over.max()) if len(over) else 0.0,
            "tool_axis_max_deg": float(ang.max()) if len(ang) else float("nan")}


def gripper_events(grip: np.ndarray) -> dict:
    g = np.asarray(grip, dtype=float)
    if g.ndim > 1:
        g = np.abs(g).sum(-1)
    if len(g) < 2 or np.ptp(g) < 1e-6:
        return {"closes": 0, "opens": 0}
    closed = g < (g.min() + g.max()) / 2
    flips = np.diff(closed.astype(int))
    return {"closes": int((flips > 0).sum()), "opens": int((flips < 0).sum())}


def episode_metrics(state: np.ndarray, actions: np.ndarray | None, length: int, success: bool, fps: float,
                    pos_slice=(0, 3), rot_slice=(3, 6), grip_slice=(6, 8), cone: tuple[np.ndarray, float] | None = None,
                    tail_frac: float = 0.3, deadlock_m: float = 0.01) -> dict:
    s = np.asarray(state, dtype=float)[:length]
    dt = 1.0 / fps
    pos = s[:, pos_slice[0]:pos_slice[1]]
    out = {"length": int(length), "success": bool(success), "time_s": length * dt}
    out["msj"] = mean_squared_jerk(pos, dt)
    out["dimensionless_jerk"] = dimensionless_jerk(pos, dt)
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=-1) / dt if len(pos) > 1 else np.zeros(0)
    out["sparc"] = sparc(speed, fps)
    out.update(path_metrics(pos))
    if rot_slice is not None and s.shape[1] >= rot_slice[1]:
        rot = axis_angle_to_matrix(s[:, rot_slice[0]:rot_slice[1]])
        if len(rot) > 1:
            out["rot_path_deg"] = float(geodesic_deg(rot[1:], rot[:-1]).sum())
        if cone is not None:
            out.update(orientation_violation(rot, cone[0], cone[1]))
    if grip_slice is not None and s.shape[1] >= grip_slice[1]:
        out.update(gripper_events(s[:, grip_slice[0]:grip_slice[1]]))
    k = max(2, int(len(pos) * tail_frac))
    out["tail_motion_m"] = float(np.linalg.norm(np.diff(pos[-k:], axis=0), axis=-1).sum()) if len(pos) > 2 else float("nan")
    out["deadlock"] = bool(not success and out["tail_motion_m"] < deadlock_m)
    if actions is not None and len(actions) > 2:
        a = np.asarray(actions, dtype=float)[:length]
        out["action_jitter"] = float(np.mean(np.abs(np.diff(a[:, :6], n=2, axis=0)))) if a.shape[1] >= 6 else float("nan")
    return out


__all__ = ["axis_angle_to_matrix", "dimensionless_jerk", "episode_metrics", "geodesic_deg", "gripper_events",
           "mean_squared_jerk", "orientation_violation", "path_metrics", "sparc"]
