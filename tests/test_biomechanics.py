"""Check biomechanics readings using synthetic landmarks."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from main import biomechanics_readings  # noqa: E402


class TestBiomechanics(unittest.TestCase):
    def setUp(self):
        self.landmarks = [SimpleNamespace(visibility=1.0) for _ in range(33)]
        self.result = SimpleNamespace(pose_landmarks=[self.landmarks])
        self.pts = np.zeros((33, 2))
        self.pts[[11, 12]] = [(0, 0), (2, 0)]
        self.pts[[23, 24]] = [(0, 1), (2, 1)]
        self.pts[[25, 26]] = [(1, 1), (2, 2)]

    def test_hip_bend_upright_torso_and_knee_difference(self):
        readings = biomechanics_readings(
            self.result, self.pts, False, {"left": 90.0, "right": 130.0}
        )
        self.assertEqual(readings, {
            "hip_left": 90.0, "hip_right": 0.0, "torso_lean_2d": 0.0, "knee_gap": 40.0,
        })

    def test_missing_landmarks_only_hide_affected_measurements(self):
        self.landmarks[11].visibility = 0.2
        readings = biomechanics_readings(
            self.result, self.pts, False, {"left": None, "right": 130.0}
        )
        self.assertEqual(readings, {
            "hip_left": None, "hip_right": 0.0, "torso_lean_2d": None, "knee_gap": None,
        })
