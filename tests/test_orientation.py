import math

import numpy as np
import torch

from surgicalvla.modules.object_encoder import rotation_6d_to_matrix
from surgicalvla.modules.orientation import (
    axis_angle_to_matrix,
    geodesic_loss_6d,
    headless_angle,
    headless_axis,
    headless_axis_loss,
    matrix_to_rotation_6d,
    quat_to_matrix,
)
from surgicalvla.perception.orientation import orientation_descriptor


def test_rotation_6d_round_trip():
    aa = torch.randn(64, 3)
    r = axis_angle_to_matrix(aa)
    assert torch.allclose(rotation_6d_to_matrix(matrix_to_rotation_6d(r)), r, atol=1e-5)
    assert torch.allclose(r @ r.transpose(-1, -2), torch.eye(3).expand(64, 3, 3), atol=1e-5)


def test_axis_angle_matches_quaternion():
    axis = torch.nn.functional.normalize(torch.randn(16, 3), dim=-1)
    angle = torch.rand(16, 1) * math.pi
    q = torch.cat([axis * torch.sin(angle / 2), torch.cos(angle / 2)], dim=-1)
    assert torch.allclose(axis_angle_to_matrix(axis * angle), quat_to_matrix(q), atol=1e-5)


def test_headless_encodings_are_sign_invariant():
    v = torch.randn(32, 3)
    assert torch.allclose(headless_axis(v), headless_axis(-v), atol=1e-6)
    theta = torch.rand(32) * 2 * math.pi
    assert torch.allclose(headless_angle(theta), headless_angle(theta + math.pi), atol=1e-5)
    assert torch.allclose(headless_axis_loss(v, -v), torch.zeros(32), atol=1e-6)
    assert torch.all(headless_axis_loss(torch.tensor([[1.0, 0, 0]]), torch.tensor([[0.0, 1, 0]])) > 0.99)


def test_geodesic_loss_is_the_rotation_angle():
    r = axis_angle_to_matrix(torch.zeros(1, 3))
    s = axis_angle_to_matrix(torch.tensor([[0.0, 0.0, 0.5]]))
    got = geodesic_loss_6d(matrix_to_rotation_6d(r), matrix_to_rotation_6d(s))
    assert torch.allclose(got, torch.tensor([0.5]), atol=1e-4)


def _bar(theta: float, size: int = 128, length: int = 50, width: int = 4) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size] - size / 2
    along = xx * math.cos(theta) + yy * math.sin(theta)
    across = -xx * math.sin(theta) + yy * math.cos(theta)
    return (np.abs(along) < length) & (np.abs(across) < width)


def test_elongated_mask_gives_its_axis_and_high_confidence():
    for theta in (0.3, 1.2, 2.5):
        d = orientation_descriptor(_bar(theta), np.zeros((128, 128)))
        assert np.allclose(d[:2], [math.cos(2 * theta), math.sin(2 * theta)], atol=0.05)
        assert d[10] > 0.8


def test_symmetric_mask_gets_near_zero_confidence():
    yy, xx = np.mgrid[:128, :128] - 64
    disc = xx**2 + yy**2 < 30**2
    d = orientation_descriptor(disc, np.zeros((128, 128)))
    assert d[10] < 0.01


def test_empty_mask_is_all_zero():
    assert not orientation_descriptor(np.zeros((8, 8), bool), None).any()
