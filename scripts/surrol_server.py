"""SurgVLA-Bench (SurRoL) simulator server.

Runs in the ``libero`` pixi environment (Python 3.10, gym 0.25, numpy 1.22) and speaks
:mod:`surgicalvla.rl.protocol` over a loopback socket, like ``scripts/libero_server.py``.

The task environments are the ones in the released SurgVLA-Bench eval scripts
(``surrol/tasks/task*_test_smolvla_eval.py``). They are loaded from the checkout at
runtime: only the imports, constants and environment classes of each script are
executed, so the model code in those scripts (LeRobot, torch) is never imported.

Prints ``@@READY@@ {"port": N}`` once it accepts connections.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import socket
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "src" / "surgicalvla" / "rl" / "protocol.py"
SURGVLA_ROOT = Path(os.environ.get("SURGVLA_ROOT", "/media/protomate/Seagate/shirish/surgical_bench/SurgVLA"))

TASKS = {
    "T1-1": ("task1", "CustomGauzePick", "pick up the gauze", 100),
    "T1-2": ("task2", "CustomNeedlePick", "pick up the needle", 100),
    "T1-3": ("task3", "NeedlePick", "touch the red blood spot on the kidney", 100),
    "T2-1": ("task4", "CustomGauzePick", "pick up the gauze", 100),
    "T2-2": ("task4", "CustomNeedlePick", "pick up the needle", 100),
    "T2-3": ("task5", "CustomVeinCoagulation", "clip the red blood point on the vein", 100),
    "T3-1": ("task6", "CustomGauzePick", "pick up the gauze and place it on the block", 150),
    "T3-2": ("task7", "CustomGauzePick", "pick up the gauze and place it on the red target point on the spleen", 150),
}
SKIP_MODULES = ("torch", "torchvision", "PIL", "lerobot", "transformers", "prismatic", "openpi")


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def load_protocol():
    spec = importlib.util.spec_from_file_location("surgicalvla_rl_protocol", PROTOCOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def skipped(node: ast.stmt) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name.split(".")[0] in SKIP_MODULES for a in node.names)
    if isinstance(node, ast.ImportFrom):
        return (node.module or "").split(".")[0] in SKIP_MODULES
    if isinstance(node, ast.ClassDef):
        return node.name.endswith("Helper")
    if isinstance(node, ast.If):
        return True
    if isinstance(node, ast.Expr):
        return True
    return False


def load_script(script: str) -> dict:
    path = SURGVLA_ROOT / "surrol" / "tasks" / f"{script}_test_smolvla_eval.py"
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if not skipped(n)]
    namespace = {"__name__": f"surgvla_{script}", "__file__": str(path)}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


def enable_egl():
    import pkgutil

    import pybullet as p

    egl = pkgutil.get_loader("eglRenderer")
    if egl is None:
        log("[surrol_server] ⚠ eglRenderer not found: TinyRenderer fallback")
        return
    plugin = p.loadPlugin(egl.get_filename(), "_eglRendererPlugin")
    log(f"[surrol_server] ✓ EGL renderer plugin {plugin}")


class Simulator:
    def __init__(self, size: int, egl: bool):
        self.size, self.egl = size, egl
        self.scripts: dict[str, dict] = {}
        self.env = None
        self.key = None

    def make(self, task: str):
        script, cls, _, _ = TASKS[task]
        if self.key == (script, cls):
            return self.env
        self.close()
        if script not in self.scripts:
            self.scripts[script] = load_script(script)
        self.env = self.scripts[script][cls](render_mode=None)
        if self.egl:
            enable_egl()
        self.key = (script, cls)
        return self.env

    def observation(self, success: bool = False, done: bool = False) -> dict:
        env = self.env
        bgr, _, _ = env.get_ecm_image(image_width=self.size, image_height=self.size)
        rgb = np.ascontiguousarray(np.asarray(bgr)[..., :3][..., ::-1], dtype=np.uint8)
        state = np.asarray(env._get_robot_state(idx=0), dtype=np.float32)
        return {"image": rgb, "state": state, "success": bool(success), "done": bool(done)}

    def reset(self, task: str, seed: int | None) -> dict:
        env = self.make(task)
        if seed is not None:
            np.random.seed(seed)
            import random

            random.seed(seed)
        evaluator = self.scripts[TASKS[task][0]].get("reset_evaluator")
        if evaluator is not None:
            evaluator()
        env.reset()
        _, _, instruction, max_steps = TASKS[task]
        return {**self.observation(), "language": instruction, "max_steps": max_steps, "scaling": float(env.SCALING)}

    def step(self, action) -> dict:
        action = np.asarray(action, dtype=np.float64)
        _, reward, done, info = self.env.step(action)
        success = bool(info.get("is_success", False))
        return {**self.observation(success, done), "reward": float(reward)}

    def close(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:  # noqa: BLE001
                pass
        self.env, self.key = None, None


def handle(sim: Simulator, request: dict) -> dict:
    cmd = request.get("cmd")
    if cmd == "tasks":
        return {"ok": True, "tasks": {k: {"language": v[2], "max_steps": v[3]} for k, v in TASKS.items()}}
    if cmd == "reset":
        return {"ok": True, "obs": sim.reset(request["task"], request.get("seed"))}
    if cmd == "step":
        return {"ok": True, "obs": sim.step(request["action"])}
    if cmd == "oracle":
        return {"ok": True, "action": np.asarray(sim.env.get_oracle_action(sim.env._get_obs()), dtype=np.float64)}
    if cmd == "close":
        sim.close()
        return {"ok": True}
    raise ValueError(f"unknown command {cmd!r}")


def serve(protocol, args):
    sim = Simulator(args.size, args.egl)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.host, args.port))
    listener.listen(1)
    port = listener.getsockname()[1]
    print(f"{protocol.READY_PREFIX} {protocol.dumps({'port': port}).decode().strip()}", flush=True)
    log(f"[surrol_server] listening on {args.host}:{port}")
    try:
        while True:
            sock, _ = listener.accept()
            channel = protocol.Channel(sock)
            try:
                while True:
                    request = channel.recv()
                    if request is None:
                        break
                    try:
                        response = handle(sim, request)
                    except Exception as exc:  # noqa: BLE001
                        response = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
                        log(f"[surrol_server] {response['error']}")
                    channel.send(response)
                    if request.get("cmd") == "close":
                        return
            finally:
                channel.close()
    finally:
        listener.close()
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--egl", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    os.environ["PYOPENGL_PLATFORM"] = "egl" if args.egl else "osmesa"
    sys.path[:0] = [str(SURGVLA_ROOT), str(SURGVLA_ROOT / "surrol" / "tasks")]
    os.chdir(SURGVLA_ROOT / "surrol" / "tasks")
    serve(load_protocol(), args)


if __name__ == "__main__":
    main()
