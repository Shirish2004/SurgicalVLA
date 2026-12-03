from __future__ import annotations

import os
import threading
import time
from collections import deque
from datetime import datetime

import pynvml


def stamp(symbol: str, msg: str) -> str:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {symbol} {msg}"
    print(line, flush=True)
    return line


class GpuGovernor:
    def __init__(self, device: int = 0, target: float = 85.0, ceiling: float = 90.0, window: int = 10,
                 period: float = 1.0, max_sleep: float = 2.0, gain: float = 0.02):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device)
        self.target, self.ceiling, self.period, self.max_sleep, self.gain = target, ceiling, period, max_sleep, gain
        self.util: deque[float] = deque(maxlen=window)
        self.mem: deque[float] = deque(maxlen=window)
        self.sleep = 0.0
        self.streak = 0
        self.max_streak = 0
        self.breaches = 0
        self.samples = 0
        self.throttled_s = 0.0
        self.peak_util = 0.0
        self.peak_mem = 0.0
        self._lock = threading.Lock()
        self._main = threading.main_thread().ident
        self._trace = os.environ.get("SVLA_GOV_TRACE", "evolution/logs/gov_trace.log")
        self._traced = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _sample(self) -> tuple[float, float]:
        u = float(pynvml.nvmlDeviceGetUtilizationRates(self.handle).gpu)
        m = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
        return u, 100.0 * m.used / m.total

    def _run(self) -> None:
        while not self._stop.is_set():
            u, m = self._sample()
            with self._lock:
                self.util.append(u)
                self.mem.append(m)
                self.samples += 1
                self.peak_util, self.peak_mem = max(self.peak_util, u), max(self.peak_mem, m)
                over = max(u, m) > self.ceiling
                self.streak = self.streak + 1 if over else 0
                self.max_streak = max(self.max_streak, self.streak)
                self.breaches += int(over)
                err = max(self.mean_util(), self.mean_mem()) - self.target
                if over:
                    err = max(err, self.ceiling - self.target)
                self.sleep = min(self.max_sleep, max(0.0, self.sleep + self.gain * err))
            if self.streak >= 2 and self._traced < 300 and self._trace:
                self._dump(u, m)
            self._stop.wait(self.period)

    def _dump(self, u: float, m: float) -> None:
        import sys
        import traceback

        frame = sys._current_frames().get(self._main)
        if frame is None:
            return
        stack = "".join(traceback.format_stack(frame, limit=12)[-8:])
        try:
            with open(self._trace, "a") as f:
                f.write(f"--- {datetime.now():%H:%M:%S} pid {os.getpid()} streak {self.streak} util {u:.0f} mem {m:.0f}\n{stack}")
            self._traced += 1
        except OSError:
            self._trace = ""

    def mean_util(self) -> float:
        return sum(self.util) / len(self.util) if self.util else 0.0

    def mean_mem(self) -> float:
        return sum(self.mem) / len(self.mem) if self.mem else 0.0

    def memory_pressure(self) -> bool:
        with self._lock:
            return self.mean_mem() > self.target

    def throttle(self) -> float:
        with self._lock:
            s = max(self.sleep, self.period * 1.5) if self.streak >= 1 else self.sleep
        if s > 0:
            time.sleep(s)
            self.throttled_s += s
        return s

    def stats(self) -> dict[str, float]:
        with self._lock:
            return {"gov/util_mean": self.mean_util(), "gov/mem_mean": self.mean_mem(), "gov/sleep_s": self.sleep,
                    "gov/throttled_s": self.throttled_s, "gov/breaches": float(self.breaches),
                    "gov/max_streak": float(self.max_streak), "gov/peak_util": self.peak_util, "gov/peak_mem": self.peak_mem}

    def close(self) -> dict[str, float]:
        self._stop.set()
        self._thread.join(timeout=2)
        return self.stats()


_GOVERNOR: GpuGovernor | None = None


def governor() -> GpuGovernor | None:
    global _GOVERNOR
    if os.environ.get("SVLA_GOVERNOR", "1") == "0":
        return None
    if _GOVERNOR is None:
        _GOVERNOR = GpuGovernor(device=int(os.environ.get("SVLA_GOVERNOR_DEVICE", "0")),
                                target=float(os.environ.get("SVLA_GPU_TARGET", "85")),
                                ceiling=float(os.environ.get("SVLA_GPU_CEILING", "90")))
    return _GOVERNOR


def throttle() -> float:
    g = governor()
    return g.throttle() if g is not None else 0.0


def throttle_if_hot(*_args) -> None:
    g = governor()
    if g is None or g.streak < 1:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    g.throttle()


def govern_layers(*roots) -> int:
    import re

    import torch

    hooked = 0
    for root in roots:
        mods = [root] if isinstance(root, torch.nn.Module) else [v for v in vars(root).values() if isinstance(v, torch.nn.Module)]
        for mod in mods:
            for m in mod.modules():
                if re.search(r"(Layer|Block)$", type(m).__name__):
                    m.register_forward_pre_hook(throttle_if_hot)
                    hooked += 1
    return hooked
