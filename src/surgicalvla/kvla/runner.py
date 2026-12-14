from __future__ import annotations

from collections import deque

import numpy as np
import torch

from surgicalvla.kvla.data import ActionSpace, state_gripper, state_pose, to_env_action
from surgicalvla.kvla.flow import POSITIVE
from surgicalvla.kvla.safety import EXECUTE_STEPS, MODES, GripperTrigger, SafetyLimits, execute_steps, filter_chunk
from surgicalvla.kvla.se3 import compose_chunk, relative_chunk


class KVLARunner:
    def __init__(self, model, space: ActionSpace, tokenizer, n_exec: int = 10, adaptive: bool = False,
                 steps: int | None = None, beta: float | None = None, limits: SafetyLimits | None = None,
                 image_order: tuple[str, ...] = ("agentview", "eye_in_hand"), max_tokens: int = 48):
        self.model, self.space, self.tok = model, space, tokenizer
        self.n_exec, self.adaptive, self.steps, self.beta, self.limits = n_exec, adaptive, steps, beta, limits
        self.image_order, self.max_tokens = image_order, max_tokens
        self.device = next(model.parameters()).device
        self.reset()

    def reset(self) -> None:
        self.queue: deque = deque()
        self.trigger = GripperTrigger()
        self.mode: torch.Tensor | None = None
        self.calls = 0

    def batch(self, images: dict[str, np.ndarray], agent_pos: np.ndarray, language: str) -> dict:
        imgs = torch.stack([torch.from_numpy(np.ascontiguousarray(images[k])).permute(2, 0, 1).float() / 255
                            for k in self.image_order])[None]
        state = torch.from_numpy(agent_pos).float()[None]
        p, r = state_pose(state, self.space)
        tok = self.tok([language.strip() + "\n"], padding="max_length", truncation=True, max_length=self.max_tokens,
                       return_tensors="pt")
        b = {"images": imgs, "state": state, "eef_pos": p, "eef_rot": r,
             "gripper": state_gripper(state, self.space),
             "tokens": tok["input_ids"], "token_mask": tok["attention_mask"].bool()}
        return {k: v.to(self.device) for k, v in b.items()}

    def filtered(self, b: dict, a: torch.Tensor) -> torch.Tensor:
        if self.limits is None:
            return a
        p0, r0 = b["eef_pos"], b["eef_rot"]
        p, r = compose_chunk(p0, r0, a[..., :3] * self.space.pos_unit, a[..., 3:9], self.space.world_frame)
        p, r, _ = filter_chunk(p0, p, r, self.limits)
        dp, dr = relative_chunk(p0, r0, p, r, self.space.world_frame)
        return torch.cat([dp / self.space.pos_unit, dr, a[..., 9:]], -1)

    @torch.no_grad()
    def plan(self, images, agent_pos, language) -> None:
        b = self.batch(images, agent_pos, language)
        if self.trigger.state is None:
            self.trigger.reset(b["gripper"].cpu() > 0.5)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.model.sample(b, steps=self.steps, beta=self.beta, indicator=POSITIVE)
        a = self.filtered(b, out["actions"].float())[0].cpu()
        n = self.n_exec
        if self.adaptive:
            self.mode, k = execute_steps(out["mode_probs"].float().cpu(), self.mode)
            n = int(k)
        self.queue.extend(a[: min(n, a.shape[0])])
        self.calls += 1

    def act(self, images: dict[str, np.ndarray], agent_pos: np.ndarray, language: str) -> np.ndarray:
        if not self.queue:
            self.plan(images, agent_pos, language)
        a = self.queue.popleft()
        g = self.trigger(a[9:10])
        return to_env_action(a[None], self.space, g)[0].numpy().astype(np.float32)


__all__ = ["EXECUTE_STEPS", "KVLARunner", "MODES"]
