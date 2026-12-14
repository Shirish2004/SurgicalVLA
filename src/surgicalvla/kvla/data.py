from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor
from torch.utils.data import Dataset

from surgicalvla.kvla.labels import self_modes, self_targets
from surgicalvla.kvla.se3 import (axis_angle_to_matrix, compose_chunk, matrix_to_axis_angle, matrix_to_rot6d,
                                  relative_chunk, rot6d_to_matrix)


@dataclass
class ActionSpace:
    pos_unit: float = 1.0
    rot_unit: float = 1.0
    grip_width: float = 0.08
    world_frame: bool = True
    rotation: str = "axis_angle"
    gripper: str = "qpos_pair"
    actions: str = "native"
    speed_eps: float = 2e-4

    def to_dict(self) -> dict:
        return asdict(self)


def euler_xyz_to_matrix(e: Tensor) -> Tensor:
    r, p, y = e.unbind(-1)
    cr, sr, cp, sp, cy, sy = r.cos(), r.sin(), p.cos(), p.sin(), y.cos(), y.sin()
    return torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                        -sp, cp * sr, cp * cr], -1).reshape(*e.shape[:-1], 3, 3)


def matrix_to_euler_xyz(m: Tensor) -> Tensor:
    pitch = torch.asin((-m[..., 2, 0]).clamp(-1, 1))
    roll = torch.atan2(m[..., 2, 1], m[..., 2, 2])
    yaw = torch.atan2(m[..., 1, 0], m[..., 0, 0])
    return torch.stack([roll, pitch, yaw], -1)


def gripper_closure(g: Tensor, width: float, kind: str = "qpos_pair") -> Tensor:
    opening = g[..., 0] - g[..., 1] if kind == "qpos_pair" else g[..., 0]
    return 1 - (opening / width).clamp(0, 1)


def state_pose(state: Tensor, space: ActionSpace | None = None) -> tuple[Tensor, Tensor]:
    rot = (space.rotation if space is not None else "axis_angle")
    r = euler_xyz_to_matrix(state[..., 3:6]) if rot == "euler_xyz" else axis_angle_to_matrix(state[..., 3:6])
    return state[..., :3], r


def state_gripper(state: Tensor, space: ActionSpace) -> Tensor:
    return gripper_closure(state[..., 6:8] if space.gripper == "qpos_pair" else state[..., 6:7], space.grip_width,
                           space.gripper)


def chunk_from_states(states: Tensor, space: ActionSpace) -> Tensor:
    if states.ndim == 2:
        return chunk_from_states(states[None], space)[0]
    p, r = state_pose(states.float(), space)
    dp, dr = relative_chunk(p[..., 0, :], r[..., 0, :, :], p[..., 1:, :], r[..., 1:, :, :], space.world_frame)
    return torch.cat([dp / space.pos_unit, dr, state_gripper(states[..., 1:, :].float(), space)[..., None]], -1)


def states_from_chunk(state0: Tensor, chunk: Tensor, space: ActionSpace, grip: Tensor | None = None) -> Tensor:
    p0, r0 = state_pose(state0.float(), space)
    p, r = compose_chunk(p0, r0, chunk[..., :3] * space.pos_unit, chunk[..., 3:9], space.world_frame)
    rot = matrix_to_euler_xyz(r) if space.rotation == "euler_xyz" else matrix_to_axis_angle(r)
    g = chunk[..., 9] if grip is None else grip
    jaw = (1 - g) * space.grip_width
    return torch.cat([p, rot, jaw[..., None]], -1)


def calibrate(states: list[Tensor], actions: list[Tensor]) -> ActionSpace:
    num_p = den_p = num_r = den_r = 0.0
    widths = []
    for s, a in zip(states, actions):
        p, r = state_pose(s.float())
        a = a.float()
        dp = p[1:] - p[:-1]
        num_p += float((dp * a[:-1, :3]).sum())
        den_p += float((a[:-1, :3] ** 2).sum())
        dr = matrix_to_axis_angle(r[1:] @ r[:-1].transpose(-1, -2))
        num_r += float((dr * a[:-1, 3:6]).sum())
        den_r += float((a[:-1, 3:6] ** 2).sum())
        widths.append(float((s[:, 6] - s[:, 7]).max()))
    return ActionSpace(num_p / max(den_p, 1e-12), num_r / max(den_r, 1e-12), max(widths), True)


def to_model_action(a: Tensor, space: ActionSpace) -> Tensor:
    rot = matrix_to_rot6d(axis_angle_to_matrix(a[..., 3:6].float() * space.rot_unit))
    grip = (a[..., 6:7].float() + 1) / 2
    return torch.cat([a[..., :3].float(), rot, grip], -1)


def to_env_action(a: Tensor, space: ActionSpace, grip: Tensor | None = None) -> Tensor:
    rot = matrix_to_axis_angle(rot6d_to_matrix(a[..., 3:9])) / space.rot_unit
    g = a[..., 9] if grip is None else grip
    return torch.cat([a[..., :3], rot, (g * 2 - 1)[..., None]], -1)


def episode_labels(state: Tensor, horizon: int, space: ActionSpace) -> dict[str, Tensor]:
    p, r = state_pose(state.float(), space)
    grip = state_gripper(state.float(), space)
    tp, tr, _ = self_targets(p, r, grip, horizon)
    return {"target_pos": tp, "target_rot6d": tr, "mode": self_modes(p, grip, space.speed_eps), "gripper": grip}


class KVLADataset(Dataset):
    def __init__(self, base, labels: dict[str, Tensor], space: ActionSpace, image_keys: list[str],
                 index_key: str = "index"):
        self.base, self.labels, self.space = base, labels, space
        self.image_keys, self.index_key = image_keys, index_key
        self.row = {int(i): k for k, i in enumerate(labels["index"].tolist())}

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> dict:
        item = self.base[i]
        k = self.row[int(item[self.index_key])]
        states = item["observation.state"].float()
        state = states[0] if states.ndim == 2 else states
        p, r = state_pose(state, self.space)
        imgs = [item[key] if item[key].ndim == 3 else item[key][0] for key in self.image_keys]
        if self.space.actions == "states":
            action = chunk_from_states(states, self.space)
            valid = ~item["observation.state_is_pad"][1:]
        else:
            action = to_model_action(item["action"], self.space)
            valid = ~item["action_is_pad"] if "action_is_pad" in item else torch.ones(action.shape[0], dtype=torch.bool)
        out = {
            "images": torch.stack(imgs).float(),
            "task": item["task"],
            "state": state,
            "eef_pos": p,
            "eef_rot": r,
            "gripper": self.labels["gripper"][k],
            "action": action,
            "action_valid": valid,
            "target_pos": self.labels["target_pos"][k],
            "target_rot6d": self.labels["target_rot6d"][k],
            "mode": self.labels["mode"][k],
            "task_index": int(item["task_index"]),
            "row": k,
        }
        for key in ("indicator", "return"):
            if key in self.labels:
                out[key] = self.labels[key][k]
        return out


def collate(items: list[dict], tokenizer, max_tokens: int = 48) -> dict:
    batch = {k: torch.stack([torch.as_tensor(it[k]) for it in items]) for k in items[0] if k != "task"}
    text = [it["task"].strip() + "\n" for it in items]
    tok = tokenizer(text, padding="max_length", truncation=True, max_length=max_tokens, return_tensors="pt")
    batch["tokens"], batch["token_mask"] = tok["input_ids"], tok["attention_mask"].bool()
    batch["task"] = [it["task"] for it in items]
    return batch


__all__ = ["chunk_from_states", "euler_xyz_to_matrix", "matrix_to_euler_xyz", "state_gripper", "states_from_chunk",
           "ActionSpace", "KVLADataset", "calibrate", "collate", "episode_labels", "gripper_closure", "state_pose",
           "to_env_action", "to_model_action"]
