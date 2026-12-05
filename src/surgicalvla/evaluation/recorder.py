from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

from surgicalvla.evaluation.halting import halting_metrics
from surgicalvla.evaluation.trajectory import episode_metrics


def _np(x) -> np.ndarray | None:
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=float)


def to_uint8(x) -> np.ndarray:
    a = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    if a.dtype != np.uint8:
        a = np.clip(a * 255.0 if a.max() <= 1.0 else a, 0, 255).astype(np.uint8)
    if a.ndim == 4 and a.shape[1] in (1, 3):
        a = a.transpose(0, 2, 3, 1)
    return a


class _Proxy:
    def __init__(self, inner, hook, before: bool = False):
        self._inner, self._hook, self._before = inner, hook, before

    def _call_hook(self, x, out) -> None:
        try:
            self._hook(x, out)
        except Exception as e:
            print(f"[recorder] hook failed: {type(e).__name__}: {e}", flush=True)

    def __call__(self, x, *a, **kw):
        if self._before:
            self._call_hook(x, None)
        out = self._inner(x, *a, **kw)
        if not self._before:
            self._call_hook(x, out)
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


class RolloutRecorder:
    def __init__(self, out_dir: Path, fps: float = 20.0, cone: tuple[np.ndarray, float] | None = None,
                 lang_mode: str = "normal"):
        self.dir = Path(out_dir) / "trajectories"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "episodes.jsonl"
        self.fps = float(fps)
        self.cone = cone
        self.lang_mode = lang_mode
        self.lock = threading.Lock()
        self.rollout = -1
        self.policy = None
        self._new()

    def _new(self) -> None:
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.p_done: list[np.ndarray] = []
        self.p_next: list[np.ndarray] = []
        self.halted: list[np.ndarray] = []
        self.step_s: list[float] = []
        self.tasks: list[str] = []
        self.frames: dict[str, list[np.ndarray]] = {}
        self._t0 = None

    def wrap(self, kwargs: dict) -> dict:
        self.rollout += 1
        self._new()
        kw = dict(kwargs)
        kw["preprocessor"] = _Proxy(kwargs["preprocessor"], self._on_obs, before=True)
        kw["postprocessor"] = _Proxy(kwargs["postprocessor"], self._on_action)
        self.policy = kwargs.get("policy")
        return kw

    def _on_obs(self, obs, _out) -> None:
        self._t0 = time.perf_counter()
        st = obs.get("observation.state") if isinstance(obs, dict) else None
        if st is not None:
            self.states.append(_np(st).reshape(_np(st).shape[0], -1))
        if isinstance(obs, dict) and not self.tasks and obs.get("task") is not None:
            self.tasks = [str(t) for t in obs["task"]]
        if isinstance(obs, dict) and os.environ.get("SVLA_SAVE_FRAMES", "0") == "1":
            for k, v in obs.items():
                if k.startswith("observation.images.") and v is not None:
                    self.frames.setdefault(k, []).append(to_uint8(v))

    def _on_action(self, _x, out) -> None:
        if self._t0 is not None:
            self.step_s.append(time.perf_counter() - self._t0)
        a = out.get("action") if isinstance(out, dict) else out
        if torch.is_tensor(a) or isinstance(a, np.ndarray):
            arr = _np(a)
            self.actions.append(arr.reshape(arr.shape[0], -1))
        term = getattr(getattr(self.policy, "model", None), "last_termination", None) or {}
        n = self.states[-1].shape[0] if self.states else 0
        self.p_done.append(_np(term["done"]) if "done" in term else np.full(n, np.nan))
        self.p_next.append(_np(term["has_next"]) if "has_next" in term else np.full(n, np.nan))
        self.halted.append(_np(term["halt"]) if "halt" in term else np.zeros(n))

    def end(self, out: dict) -> None:
        with self.lock:
            if not self.states:
                return
            done = out["done"].to(int)
            succ_steps = out["success"].to(int)
            n, t_max = done.shape
            first = torch.argmax(done, dim=1)
            lengths = torch.where(done.any(dim=1), first + 1, torch.full_like(first, t_max)).tolist()
            s_any = succ_steps.any(dim=1).tolist()
            s_first = torch.argmax(succ_steps, dim=1).tolist()
            S = np.stack(self.states, 1)
            A = np.stack(self.actions, 1) if self.actions else None
            P = np.stack(self.p_done, 1) if self.p_done else None
            H = np.stack(self.halted, 1) if self.halted else None
            lat = np.asarray(self.step_s)
            recs = []
            for i in range(n):
                ep = episode_metrics(S[i], None if A is None else A[i], int(lengths[i]), bool(s_any[i]), self.fps,
                                     cone=self.cone)
                ep.update({"rollout": self.rollout, "row": i, "task": self.tasks[i] if i < len(self.tasks) else "",
                           "lang_mode": self.lang_mode})
                if P is not None and np.isfinite(P[i]).any():
                    ep.update(halting_metrics(P[i], int(s_first[i]) if s_any[i] else None, int(lengths[i]),
                                              halted=H[i] if H is not None and H[i].any() else None))
                recs.append(ep)
            summary = {"type": "latency", "rollout": self.rollout, "step_ms_mean": float(lat.mean() * 1e3) if lat.size else None,
                       "step_ms_p95": float(np.quantile(lat, 0.95) * 1e3) if lat.size else None,
                       "step_ms_p99": float(np.quantile(lat, 0.99) * 1e3) if lat.size else None,
                       "step_ms_max": float(lat.max() * 1e3) if lat.size else None, "n_steps": int(lat.size)}
            with self.path.open("a") as f:
                for r in recs:
                    f.write(json.dumps(r, default=float) + "\n")
                f.write(json.dumps(summary) + "\n")
            if os.environ.get("SVLA_SAVE_TRAJ", "1") == "1":
                np.savez_compressed(self.dir / f"r{self.rollout:04d}.npz", state=S, lengths=np.asarray(lengths),
                                    success=np.asarray(s_any), **({"action": A} if A is not None else {}),
                                    **({"p_done": P} if P is not None else {}))
            if self.frames:
                np.savez_compressed(self.dir / f"f{self.rollout:04d}.npz", tasks=np.asarray(self.tasks),
                                    **{k.removeprefix("observation.images."): np.stack(v, 1) for k, v in self.frames.items()})


def perturb_tasks(descriptions: list[str], mode: str) -> dict[str, str]:
    uniq = list(dict.fromkeys(descriptions))
    if mode == "blank":
        return {d: "" for d in uniq}
    if mode == "swap" and len(uniq) > 1:
        return {d: uniq[(i + 1) % len(uniq)] for i, d in enumerate(uniq)}
    return {d: d for d in uniq}


__all__ = ["RolloutRecorder", "perturb_tasks", "to_uint8"]
