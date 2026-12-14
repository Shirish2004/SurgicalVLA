"""SurgVLA-Bench action adapter and task metadata.

The released eval scripts take a 7-D VLA action
``[dx, dy, dz, da, db, dc, grip]``, convert it to the 5-D SurRoL action
``[dx, dy, dz, dyaw, grip]``, and binarise the gripper at every step. This module
reproduces that interface exactly so every arm and baseline uses the same code,
and so the adapter can be tested without PyBullet.

Reference: ``VCL-HNU/SurgVLA``, ``surrol/tasks/task*_test_*_eval.py``:
``convert_7d_to_5d_standalone`` and the loop's ``action[4] - 0.3`` threshold.

SurRoL is a 1-DoF-yaw environment: dimensions 3 and 4 (``da``, ``db``) are
ignored by the released adapter. Do not "improve" that here; a rotation-aware
model still has to pass through the benchmark's action interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCALING = 5.0
POSITION_DIVISOR = 0.01
YAW_LIMIT = 0.4
GRIPPER_OFFSET = 0.3
GRIPPER_CLOSED = -0.5
GRIPPER_OPEN = 0.5


@dataclass(frozen=True)
class TaskSpec:
    """One SurgVLA-Bench task, matching the released eval scripts."""

    task_id: str
    level: str
    name: str
    script: str
    instruction: str
    max_steps: int
    dataset_split: str


# The seven released eval scripts cover eight tasks: task4 evaluates T2-1 and
# T2-2. The L2 model is trained on level_2_1; level_2_2 is the contrastive
# instruction variant used for the paper's prompt analysis.
TASK_SPECS: dict[str, TaskSpec] = {
    "T1-1": TaskSpec("T1-1", "L1", "Gauze Pick", "task1", "pick up the gauze", 100, "level_1"),
    "T1-2": TaskSpec("T1-2", "L1", "Needle Pick", "task2", "pick up the needle", 100, "level_1"),
    "T1-3": TaskSpec(
        "T1-3", "L1", "Electrocoagulation", "task3",
        "touch the red blood spot on the kidney", 100, "level_1",
    ),
    "T2-1": TaskSpec("T2-1", "L2", "Gauze Pick + distractors", "task4", "pick up the gauze", 100, "level_2_1"),
    "T2-2": TaskSpec("T2-2", "L2", "Needle Pick + distractors", "task4", "pick up the needle", 100, "level_2_1"),
    "T2-3": TaskSpec(
        "T2-3", "L2", "Vessel Clipping", "task5",
        "clip the red blood point on the vein", 100, "level_2_1",
    ),
    "T3-1": TaskSpec(
        "T3-1", "L3", "Pick and Place", "task6",
        "pick up the gauze and place it on the block", 150, "level_3",
    ),
    "T3-2": TaskSpec(
        "T3-2", "L3", "Hemostasis", "task7",
        "pick up the gauze and place it on the red target point on the spleen", 150, "level_3",
    ),
}

LEVEL_TASKS: dict[str, tuple[str, ...]] = {
    "L1": ("T1-1", "T1-2", "T1-3"),
    "L2": ("T2-1", "T2-2", "T2-3"),
    "L3": ("T3-1", "T3-2"),
}

TASK_IDS: tuple[str, ...] = tuple(TASK_SPECS)


def task(task_id: str) -> TaskSpec:
    """Return the spec for ``task_id``; raise ``KeyError`` for an unknown id."""
    try:
        return TASK_SPECS[task_id]
    except KeyError as exc:
        raise KeyError(f"unknown SurgVLA task {task_id!r}; expected one of {TASK_IDS}") from exc


def convert_7d_to_5d(action, scaling: float = SCALING) -> np.ndarray:
    """Convert a 7-D VLA action to the released 5-D SurRoL action.

    ``delta_pos = [dx, dy, dz] / 0.01 / scaling``; if its max absolute value is
    greater than 1 it is divided by that value; yaw is ``dc`` clipped to
    ``[-0.4, 0.4]``; the gripper channel is passed through unchanged.
    """
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    if a.size != 7:
        raise ValueError(f"expected a 7-D action, got shape {a.shape}")
    dx, dy, dz, _da, _db, dc, grip = a
    delta_pos = np.array([dx, dy, dz], dtype=np.float64) / POSITION_DIVISOR / float(scaling)
    max_abs = float(np.abs(delta_pos).max())
    if max_abs > 1.0:
        delta_pos = delta_pos / max_abs
    delta_yaw = float(np.clip(dc, -YAW_LIMIT, YAW_LIMIT))
    return np.array([delta_pos[0], delta_pos[1], delta_pos[2], delta_yaw, grip], dtype=np.float64)


def binarize_gripper(grip: float, offset: float = GRIPPER_OFFSET) -> float:
    """Map a continuous gripper command to the released binary command.

    The eval scripts compute ``grip - 0.3`` and return ``-0.5`` when negative,
    ``+0.5`` otherwise. At exactly 0.3 the result is open.
    """
    return GRIPPER_CLOSED if float(grip) - float(offset) < 0.0 else GRIPPER_OPEN


def to_env_action(action, scaling: float = SCALING) -> np.ndarray:
    """Full released pipeline: 7-D VLA action -> binarised 5-D SurRoL action."""
    out = convert_7d_to_5d(action, scaling=scaling)
    out[4] = binarize_gripper(out[4])
    return out


__all__ = [
    "GRIPPER_CLOSED",
    "GRIPPER_OFFSET",
    "GRIPPER_OPEN",
    "LEVEL_TASKS",
    "POSITION_DIVISOR",
    "SCALING",
    "TASK_IDS",
    "TASK_SPECS",
    "YAW_LIMIT",
    "TaskSpec",
    "binarize_gripper",
    "convert_7d_to_5d",
    "task",
    "to_env_action",
]
