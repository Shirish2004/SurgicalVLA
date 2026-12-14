"""SurgVLA-Bench task metadata and 7-D -> 5-D action adapter.

These tests run without PyBullet or the simulator. They pin the released
conversion so every arm and baseline uses one interface.
"""

from __future__ import annotations

import numpy as np
import pytest

from surgicalvla.evaluation.surgvla import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    LEVEL_TASKS,
    SCALING,
    TASK_IDS,
    TASK_SPECS,
    binarize_gripper,
    convert_7d_to_5d,
    task,
    to_env_action,
)


def test_task_table_is_complete():
    assert len(TASK_IDS) == 8
    assert set(TASK_IDS) == set(TASK_SPECS)
    assert LEVEL_TASKS == {
        "L1": ("T1-1", "T1-2", "T1-3"),
        "L2": ("T2-1", "T2-2", "T2-3"),
        "L3": ("T3-1", "T3-2"),
    }
    for level, ids in LEVEL_TASKS.items():
        assert all(TASK_SPECS[t].level == level for t in ids)
    assert sum(len(v) for v in LEVEL_TASKS.values()) == len(TASK_IDS)


def test_step_limits_match_published_protocol():
    for spec in TASK_SPECS.values():
        assert spec.max_steps == (150 if spec.level == "L3" else 100)


def test_instructions_match_released_scripts():
    assert task("T1-1").instruction == "pick up the gauze"
    assert task("T1-2").instruction == "pick up the needle"
    assert task("T1-3").instruction == "touch the red blood spot on the kidney"
    assert task("T2-1").instruction == "pick up the gauze"
    assert task("T2-2").instruction == "pick up the needle"
    assert task("T2-3").instruction == "clip the red blood point on the vein"
    assert task("T3-1").instruction == "pick up the gauze and place it on the block"
    assert task("T3-2").instruction == "pick up the gauze and place it on the red target point on the spleen"


def test_level2_uses_the_simple_instruction_split():
    assert task("T2-1").dataset_split == "level_2_1"
    assert task("T2-2").dataset_split == "level_2_1"
    assert task("T2-3").dataset_split == "level_2_1"


def test_unknown_task_raises():
    with pytest.raises(KeyError, match="unknown SurgVLA task"):
        task("T9-9")


def test_conversion_scales_and_keeps_yaw_and_gripper():
    out = convert_7d_to_5d([0.05, -0.02, 0.01, 0.0, 0.0, 0.1, -0.4], scaling=SCALING)
    np.testing.assert_allclose(out[:3], np.array([0.05, -0.02, 0.01]) / 0.01 / SCALING)
    assert out[3] == pytest.approx(0.1)
    assert out[4] == pytest.approx(-0.4)


def test_conversion_clips_yaw():
    assert convert_7d_to_5d([0, 0, 0, 0, 0, 1.0, 0])[3] == pytest.approx(0.4)
    assert convert_7d_to_5d([0, 0, 0, 0, 0, -1.0, 0])[3] == pytest.approx(-0.4)


def test_conversion_normalises_large_position_delta():
    out = convert_7d_to_5d([1.0, 0.5, 0.0, 0, 0, 0, 0], scaling=1.0)
    assert np.abs(out[:3]).max() == pytest.approx(1.0)
    np.testing.assert_allclose(out[:3], [1.0, 0.5, 0.0])


def test_conversion_ignores_pitch_and_roll():
    a = convert_7d_to_5d([0.01, 0.02, 0.03, 0.7, -0.7, 0.2, 0.1])
    b = convert_7d_to_5d([0.01, 0.02, 0.03, -0.1, 0.4, 0.2, 0.1])
    np.testing.assert_array_equal(a, b)


def test_conversion_rejects_wrong_shape():
    with pytest.raises(ValueError, match="expected a 7-D action"):
        convert_7d_to_5d([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_gripper_threshold_matches_release():
    assert binarize_gripper(-1.0) == GRIPPER_CLOSED
    assert binarize_gripper(0.0) == GRIPPER_CLOSED
    assert binarize_gripper(0.29) == GRIPPER_CLOSED
    assert binarize_gripper(0.30) == GRIPPER_OPEN
    assert binarize_gripper(0.31) == GRIPPER_OPEN
    assert binarize_gripper(1.0) == GRIPPER_OPEN


def test_full_pipeline_matches_release_recipe():
    action = np.array([0.05, -0.02, 0.01, 0.0, 0.0, 0.1, 0.25])
    expected = convert_7d_to_5d(action, scaling=SCALING)
    expected[4] = -0.5  # 0.25 - 0.3 < 0
    np.testing.assert_array_equal(to_env_action(action), expected)
