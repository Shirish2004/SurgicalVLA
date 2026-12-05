"""Training targets derived from the raw demonstrations alone (proprio state and actions).

Keyed by ``(episode_index, frame_index)`` like ``SidecarTargets``. Every target is computed
from the demonstrated trajectory (no label, no simulator state):

* ``demo.future_pos (H, 3)``, ``demo.future_rot6d (H, 6)``: end-effector displacement and
  rotation ``k`` frames ahead for each anticipation horizon; ``demo.horizon_valid (H,)``;
* ``demo.grip_event (H,)``: the gripper command changes state within the next ``k`` frames;
* ``demo.progress``: normalised time in the episode; ``demo.phase``: current segment;
* hindsight sub-goal = the next keyframe (``phases.phase_boundaries``: gripper events and speed
  minima): ``demo.subgoal_pos``, ``demo.subgoal_rot6d``, ``demo.time_to_subgoal``,
  ``demo.subgoal_phase``, ``demo.subgoal_complete`` (keyframe reached within one chunk);
* ``demo.memory``: progress, phase one-hot and completion of the frame one chunk earlier, the
  compact state summary the policy carries across chunks at inference.

Orientation targets need an end-effector rotation in the state (``rot_format`` not ``none``);
otherwise they are returned with zero validity.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from surgicalvla.pseudolabels.phases import phase_boundaries, phase_ids


@dataclass(frozen=True)
class ProprioLayout:
    pos: tuple[int, int] | None = None
    rot: tuple[int, int] | None = None
    rot_format: str = "none"
    gripper_action_dims: tuple[int, ...] = field(default_factory=tuple)

    @classmethod
    def from_config(cls, config) -> ProprioLayout:
        pos = tuple(getattr(config, "proprio_pos_slice", []) or []) or None
        rot = tuple(getattr(config, "proprio_rot_slice", []) or []) or None
        return cls(pos, rot, getattr(config, "proprio_rot_format", "none"), tuple(getattr(config, "gripper_dims", [])))


def rot6d_np(rot: np.ndarray, fmt: str) -> np.ndarray:
    from surgicalvla.modules.orientation import matrix_to_rotation_6d, to_matrix

    return matrix_to_rotation_6d(to_matrix(torch.as_tensor(rot, dtype=torch.float64), fmt)).numpy().astype(np.float32)


def load_trajectories(root: str | Path, cache_dir: str | Path | None = None) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """``episode -> (state (T, S), action (T, A))`` from a LeRobot dataset's parquet files (no images)."""
    import pyarrow.parquet as pq

    files = sorted(Path(root).glob("data/**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet data under {root}")
    key = hashlib.sha1(json.dumps([(f.name, f.stat().st_size) for f in files]).encode()).hexdigest()[:12]
    npz = Path(cache_dir) / f"demo-{key}.npz" if cache_dir else None
    if npz is not None and npz.exists():
        z = np.load(npz)
        return {int(e): (z[f"s{e}"], z[f"a{e}"]) for e in z["episodes"]}
    cols = ["episode_index", "frame_index", "observation.state", "action"]
    parts = [pq.read_table(f, columns=cols) for f in files]
    ep = np.concatenate([p.column("episode_index").to_numpy() for p in parts])
    fr = np.concatenate([p.column("frame_index").to_numpy() for p in parts])
    st = np.concatenate([np.stack(p.column("observation.state").to_numpy(zero_copy_only=False)) for p in parts])
    ac = np.concatenate([np.stack(p.column("action").to_numpy(zero_copy_only=False)) for p in parts])
    out = {}
    for e in np.unique(ep):
        rows = np.flatnonzero(ep == e)
        rows = rows[np.argsort(fr[rows])]
        out[int(e)] = (st[rows].astype(np.float32), ac[rows].astype(np.float32))
    if npz is not None:
        npz.parent.mkdir(parents=True, exist_ok=True)
        tmp = npz.with_suffix(".tmp.npz")
        np.savez(tmp, episodes=np.array(sorted(out)), **{f"s{e}": s for e, (s, _) in out.items()},
                 **{f"a{e}": a for e, (_, a) in out.items()})
        tmp.replace(npz)
    return out


class DemoTargets:
    def __init__(self, trajectories: dict[int, tuple[np.ndarray, np.ndarray]], layout: ProprioLayout,
                 horizons: list[int], num_phases: int = 4, chunk: int = 50, memory_lags: list[int] | None = None,
                 memory_mode: str = "lag"):
        self.traj = trajectories
        self.layout = layout
        self.horizons = [int(h) for h in horizons]
        self.num_phases = int(num_phases)
        self.chunk = int(chunk)
        self.memory_lags = [int(x) for x in memory_lags] if memory_lags else [self.chunk]
        self._rng = np.random.default_rng()
        self.memory_mode = memory_mode
        self._ep: dict[int, dict] = {}

    @property
    def has_rotation(self) -> bool:
        return self.layout.rot is not None and self.layout.rot_format != "none"

    def _episode(self, ep: int) -> dict | None:
        if ep in self._ep:
            return self._ep[ep]
        if ep not in self.traj:
            return None
        state, action = self.traj[ep]
        t = len(state)
        lay = self.layout
        pos = state[:, lay.pos[0]:lay.pos[1]] if lay.pos else np.zeros((t, 3), np.float32)
        rot6 = rot6d_np(state[:, lay.rot[0]:lay.rot[1]], lay.rot_format) if self.has_rotation else np.zeros((t, 6), np.float32)
        grip = np.zeros(t, bool)
        for d in lay.gripper_action_dims:
            g = action[:, d]
            closed = g > (g.min() + g.max()) / 2 if np.ptp(g) > 1e-6 else np.zeros(t, bool)
            grip |= np.r_[False, closed[1:] != closed[:-1]]
        keys = phase_boundaries(state, action, list(lay.gripper_action_dims)).frames if t > 2 else np.zeros(0, int)
        keys = np.unique(np.r_[keys[(keys > 0) & (keys < t)], t - 1])
        d = {"T": t, "pos": pos, "rot6": rot6, "grip_cum": np.cumsum(grip), "keys": keys,
             "phase": phase_ids(t, keys[:-1])}
        self._ep[ep] = d
        return d

    def frame_targets(self, ep: int, frame: int) -> dict[str, np.ndarray]:
        h = len(self.horizons)
        mem_dim = self.num_phases + 3
        out = {"demo.future_pos": np.zeros((h, 3), np.float32), "demo.future_rot6d": np.zeros((h, 6), np.float32),
               "demo.grip_event": np.zeros(h, np.float32), "demo.horizon_valid": np.zeros(h, np.float32),
               "demo.rot_valid": np.float32(0), "demo.progress": np.float32(0), "demo.phase": np.int64(0),
               "demo.subgoal_pos": np.zeros(3, np.float32), "demo.subgoal_rot6d": np.zeros(6, np.float32),
               "demo.time_to_subgoal": np.float32(0), "demo.subgoal_phase": np.int64(0),
               "demo.subgoal_complete": np.float32(0), "demo.memory": np.zeros(mem_dim, np.float32),
               "demo.frames_left": np.float32(0), "demo.has_next": np.float32(0), "demo.valid": np.float32(0)}
        d = self._episode(int(ep))
        if d is None:
            return out
        t, n = int(np.clip(frame, 0, d["T"] - 1)), d["T"]
        for i, k in enumerate(self.horizons):
            j = min(t + k, n - 1)
            out["demo.future_pos"][i] = d["pos"][j] - d["pos"][t]
            out["demo.future_rot6d"][i] = d["rot6"][j]
            out["demo.grip_event"][i] = float(d["grip_cum"][j] > d["grip_cum"][t])
            out["demo.horizon_valid"][i] = float(t + k <= n - 1)
        out["demo.rot_valid"] = np.float32(self.has_rotation)
        out["demo.progress"] = np.float32(t / max(n - 1, 1))
        out["demo.phase"] = np.int64(min(int(d["phase"][t]), self.num_phases - 1))
        kf = int(d["keys"][np.searchsorted(d["keys"], t, side="right")]) if t < d["keys"][-1] else n - 1
        out["demo.subgoal_pos"] = d["pos"][kf] - d["pos"][t]
        out["demo.subgoal_rot6d"] = d["rot6"][kf]
        out["demo.time_to_subgoal"] = np.float32(min(1.0, (kf - t) / self.chunk))
        out["demo.subgoal_phase"] = np.int64(min(int(d["phase"][kf]), self.num_phases - 1))
        out["demo.subgoal_complete"] = np.float32(kf - t <= self.chunk)
        out["demo.memory"] = self.memory(d, self.memory_frame(d, t))
        out["demo.frames_left"] = np.float32(n - 1 - t)
        out["demo.has_next"] = np.float32(kf < n - 1)
        out["demo.valid"] = np.float32(1)
        return out

    def memory_frame(self, d: dict, t: int) -> int:
        if self.memory_mode == "event":
            ev = d["keys"][:-1][: self.num_phases - 1]
            ev = ev[ev <= t]
            return int(ev[-1]) if len(ev) else -1
        lag = self.memory_lags[0] if len(self.memory_lags) == 1 else int(self._rng.choice(self.memory_lags))
        return t - lag

    def memory(self, d: dict, t: int) -> np.ndarray:
        m = np.zeros(self.num_phases + 3, np.float32)
        if t < 0:
            return m
        n = d["T"]
        kf = int(d["keys"][np.searchsorted(d["keys"], t, side="right")]) if t < d["keys"][-1] else n - 1
        m[0] = t / max(n - 1, 1)
        m[1 + min(int(d["phase"][t]), self.num_phases - 1)] = 1
        m[self.num_phases + 1] = float(kf - t <= self.chunk)
        m[self.num_phases + 2] = 1
        return m

    def for_batch(self, episode_index, frame_index) -> dict[str, torch.Tensor]:
        eps = torch.as_tensor(episode_index).reshape(-1).tolist()
        frames = torch.as_tensor(frame_index).reshape(-1).tolist()
        rows = [self.frame_targets(int(e), int(f)) for e, f in zip(eps, frames, strict=True)]
        return {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}


__all__ = ["DemoTargets", "ProprioLayout", "load_trajectories", "rot6d_np"]
