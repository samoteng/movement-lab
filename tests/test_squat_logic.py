"""Tests for the angle and rep-counting logic. Run from the repo root:

    python -m unittest discover tests -v
"""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from geometry import joint_angle  # noqa: E402
from squat_counter import DOWN, TRACKING_TIMEOUT_MS, UP, SquatCounter  # noqa: E402


class TestJointAngle(unittest.TestCase):
    def test_right_angle(self):
        self.assertAlmostEqual(joint_angle((1, 0), (0, 0), (0, 1)), 90.0)

    def test_straight_line(self):
        self.assertAlmostEqual(joint_angle((0, -1), (0, 0), (0, 1)), 180.0)

    def test_folded(self):
        self.assertAlmostEqual(joint_angle((1, 0), (0, 0), (2, 0)), 0.0)

    def test_45_degrees(self):
        self.assertAlmostEqual(joint_angle((1, 0), (0, 0), (1, 1)), 45.0)

    def test_translation_and_scale_invariant(self):
        base = joint_angle((1, 0), (0, 0), (1, 1))
        moved = joint_angle((105, 50), (100, 50), (130, 80))
        self.assertAlmostEqual(base, moved)

    def test_coincident_points_is_nan(self):
        self.assertTrue(math.isnan(joint_angle((0, 0), (0, 0), (1, 1))))


def feed(counter, angles):
    for a in angles:
        counter.update(a)
    return counter.reps



class TestSquatCounter(unittest.TestCase):
    def setUp(self):
        # smoothing=1 disables the EMA so the state-machine logic is tested directly
        self.counter = SquatCounter(down_threshold=100, up_threshold=160, smoothing=1.0)

    def test_full_squats_counted(self):
        one_rep = [175, 140, 90, 80, 120, 170]
        self.assertEqual(feed(self.counter, one_rep * 10), 10)

    def test_partial_squat_not_counted(self):
        self.assertEqual(feed(self.counter, [175, 130, 110, 130, 175]), 0)

    def test_rep_counted_only_on_return_to_up(self):
        feed(self.counter, [175, 90])
        self.assertEqual(self.counter.state, DOWN)
        self.assertEqual(self.counter.reps, 0)
        feed(self.counter, [170])
        self.assertEqual(self.counter.state, UP)
        self.assertEqual(self.counter.reps, 1)

    def test_noise_inside_hysteresis_band_ignored(self):
        # Jitter around 130 (between the thresholds) must never count
        self.assertEqual(feed(self.counter, [175, 125, 135, 128, 140, 122, 175] * 5), 0)

    def test_missing_frames_hold_state(self):
        angles = [175, 90, None, None, math.nan, 170]
        for timestamp_ms, angle in enumerate(angles):
            self.counter.update(angle, timestamp_ms=timestamp_ms * 100)
        self.assertEqual(self.counter.reps, 1)

    def test_long_tracking_gap_cancels_pending_rep(self):
        self.counter.update(175, timestamp_ms = 0)
        self.counter.update(90, timestamp_ms = 100)
        self.counter.update(None, timestamp_ms = 200)
        self.counter.update(175, timestamp_ms = 1500)

        self.assertEqual(self.counter.reps, 0)

    def test_exactly_100_degrees(self):
        feed(self.counter, [175, 140, 100])
        self.assertEqual(self.counter.state, UP)

    def test_other_leg_cannot_complete_pending_rep(self):
        self.counter.update(90, timestamp_ms=100, side="left")

        self.assertEqual(self.counter.locked_leg(200), "left")
        self.assertFalse(self.counter.update(175, timestamp_ms=200, side="right"))
        self.assertEqual(self.counter.state, DOWN)
        self.assertTrue(self.counter.update(175, timestamp_ms=300, side="left"))
        self.assertIsNone(self.counter.locked_leg(300))

    def test_timeout_releases_leg_and_preserves_completed_reps(self):
        self.counter.update(90, timestamp_ms=0, side="left")
        self.counter.update(175, timestamp_ms=100, side="left")
        self.counter.update(90, timestamp_ms=200, side="left")
        expired_at = 200 + TRACKING_TIMEOUT_MS

        self.assertEqual(self.counter.locked_leg(expired_at - 1), "left")
        self.assertIsNone(self.counter.locked_leg(expired_at))
        self.assertFalse(self.counter.update(175, timestamp_ms=expired_at, side="right"))
        self.assertEqual((self.counter.state, self.counter.reps), (UP, 1))

    def test_switching_legs_while_up_restarts_smoothing(self):
        counter = SquatCounter(smoothing=0.4)
        counter.update(120, side="left")
        counter.update(175, side="right")
        self.assertEqual(counter.angle, 175)


    def test_smoothing_suppresses_single_frame_spike(self):
        counter = SquatCounter(down_threshold=100, up_threshold=160, smoothing=0.4)
        # One wild outlier frame (40 deg) while standing should not trigger DOWN
        self.assertEqual(feed(counter, [175] * 5 + [40] + [175] * 5), 0)
        self.assertEqual(counter.state, UP)

    def test_reset(self):
        feed(self.counter, [175, 90, 170])
        self.counter.reset()
        self.assertEqual((self.counter.reps, self.counter.state, self.counter.angle), (0, UP, None))

    def test_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            SquatCounter(down_threshold=160, up_threshold=100)


if __name__ == "__main__":
    unittest.main()
