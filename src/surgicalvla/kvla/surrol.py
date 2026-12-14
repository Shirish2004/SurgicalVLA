from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from collections import deque
from pathlib import Path

import numpy as np
import torch

from surgicalvla.evaluation.surgvla import to_env_action
from surgicalvla.kvla.data import ActionSpace, state_gripper, state_pose, states_from_chunk
from surgicalvla.kvla.flow import POSITIVE
from surgicalvla.rl.protocol import READY_PREFIX, connect

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVER = REPO_ROOT / "scripts" / "surrol_server.py"
STRIP_ENV = ("PYTHONPATH", "PYTHONHOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PYTHON_EXE", "VIRTUAL_ENV")
LEVEL_TASKS = {"level_1": ("T1-1", "T1-2", "T1-3"), "level_21": ("T2-1", "T2-2", "T2-3"),
               "level_3": ("T3-1", "T3-2")}


class SurRoLClient:
    def __init__(self, channel, process: subprocess.Popen | None = None):
        self.channel, self.process = channel, process

    @classmethod
    def spawn(cls, size: int = 224, log_path: Path | None = None, timeout: float = 300.0) -> SurRoLClient:
        pixi = shutil.which("pixi") or str(Path.home() / ".pixi" / "bin" / "pixi")
        env = {k: v for k, v in os.environ.items() if k not in STRIP_ENV} | {"PYTHONUNBUFFERED": "1",
                                                                            "PYTHONNOUSERSITE": "1",
                                                                            "PYTHONDONTWRITEBYTECODE": "1"}
        err = open(log_path, "ab") if log_path else subprocess.DEVNULL
        proc = subprocess.Popen([pixi, "run", "--manifest-path", str(REPO_ROOT / "pixi.toml"), "-e", "libero",
                                 "python", str(SERVER), "--port", "0", "--size", str(size)],
                                cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=err)
        for raw in proc.stdout:
            line = raw.decode(errors="replace").strip()
            if line.startswith(READY_PREFIX):
                port = json.loads(line[len(READY_PREFIX):])["port"]
                return cls(connect("127.0.0.1", port, timeout=timeout), proc)
        raise RuntimeError(f"SurRoL server exited with code {proc.wait()} before it was ready")

    def request(self, **message) -> dict:
        self.channel.send(message)
        reply = self.channel.recv()
        if reply is None or not reply.get("ok"):
            raise RuntimeError((reply or {}).get("error", "SurRoL server closed the connection"))
        return reply

    def reset(self, task: str, seed: int | None = None) -> dict:
        return self.request(cmd="reset", task=task, seed=seed)["obs"]

    def step(self, action: np.ndarray) -> dict:
        return self.request(cmd="step", action=np.asarray(action, dtype=np.float64))["obs"]

    def close(self) -> None:
        try:
            self.request(cmd="close")
        except Exception:  # noqa: BLE001
            pass
        self.channel.close()
        if self.process is not None:
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def wrap(a: np.ndarray) -> np.ndarray:
    return (a + math.pi) % (2 * math.pi) - math.pi


class SurgRunner:
    def __init__(self, model, space: ActionSpace, tokenizer, n_exec: int = 10, steps: int | None = None,
                 beta: float | None = None, max_tokens: int = 48, scaling: float = 5.0):
        self.model, self.space, self.tok = model, space, tokenizer
        self.n_exec, self.steps, self.beta, self.max_tokens, self.scaling = n_exec, steps, beta, max_tokens, scaling
        self.device = next(model.parameters()).device
        self.reset()

    def reset(self) -> None:
        self.queue: deque = deque()
        self.calls = 0

    def batch(self, image: np.ndarray, state: np.ndarray, language: str) -> dict:
        img = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255
        s = torch.from_numpy(state).float()[None]
        p, r = state_pose(s, self.space)
        tok = self.tok([language.strip() + "\n"], padding="max_length", truncation=True, max_length=self.max_tokens,
                       return_tensors="pt")
        b = {"images": torch.stack([img, img])[None], "state": s, "eef_pos": p, "eef_rot": r,
             "gripper": state_gripper(s, self.space), "tokens": tok["input_ids"],
             "token_mask": tok["attention_mask"].bool()}
        return {k: v.to(self.device) for k, v in b.items()}

    @torch.no_grad()
    def plan(self, image: np.ndarray, state: np.ndarray, language: str) -> np.ndarray:
        b = self.batch(image, state, language)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.model.sample(b, steps=self.steps, beta=self.beta, indicator=POSITIVE)
        chunk = out["actions"].float()[0].cpu()
        states = states_from_chunk(torch.from_numpy(state).float()[None], chunk[None], self.space)[0].numpy()
        self.queue.extend(states[: self.n_exec])
        self.calls += 1
        return states

    def act(self, image: np.ndarray, state: np.ndarray, language: str) -> np.ndarray:
        if not self.queue:
            self.plan(image, state, language)
        target = self.queue.popleft()
        delta = np.concatenate([target[:3] - state[:3], wrap(target[3:6] - state[3:6])])
        closure = 1 - target[6] / self.space.grip_width
        return np.concatenate([delta, [1.0 if closure < 0.5 else -1.0]]).astype(np.float64)

    def env_action(self, action7: np.ndarray) -> np.ndarray:
        return to_env_action(action7, scaling=self.scaling)


def write_video(path: Path, frames: list[np.ndarray], fps: int = 10) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for f in frames:
            box.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")))
        box.mux(stream.encode())


def annotate(frame: np.ndarray, text: str) -> np.ndarray:
    import cv2

    out = cv2.resize(frame, (448, 448), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(out, (0, 0), (448, 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def rollout(env: SurRoLClient, runner: SurgRunner, task: str, seed: int, throttle=None) -> dict:
    runner.reset()
    obs = env.reset(task, seed)
    runner.scaling = obs.get("scaling", runner.scaling)
    language, horizon = obs["language"], int(obs["max_steps"])
    frames, success, t = [annotate(obs["image"], f"{task} seed {seed} t=0")], False, 0
    while t < horizon:
        a7 = runner.act(obs["image"], obs["state"], language)
        obs = env.step(runner.env_action(a7))
        t += 1
        success = bool(obs["success"])
        grip = "close" if a7[6] < 0 else "open"
        frames.append(annotate(obs["image"], f"{task} seed {seed} t={t} {grip}{' SUCCESS' if success else ''}"))
        if throttle is not None:
            throttle()
        if success or obs["done"]:
            break
    return {"task": task, "seed": seed, "success": success, "steps": t, "calls": runner.calls,
            "language": language, "frames": frames}


__all__ = ["LEVEL_TASKS", "SurRoLClient", "SurgRunner", "annotate", "rollout", "write_video"]
