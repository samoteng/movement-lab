"""Tests for calculate_timestamp. Run from the repo root:

    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from main import calculate_timestamp  # noqa: E402


class TestCalculateTimestamp(unittest.TestCase):
    def test_file_normal_timestamp(self):
        ts = calculate_timestamp(is_file=True, frame_idx=4, video_fps=25,
                                 last_ts=120, now_ms=0)
        self.assertEqual(ts, 160)

    def test_file_duplicate_timestamp(self): 
        ts = calculate_timestamp(is_file=True, frame_idx=4, video_fps=25, 
                                 last_ts=160, now_ms=0)
        self.assertEqual(ts, 161)

    def test_camera_normal_timestamp(self):
        ts = calculate_timestamp(is_file=False, frame_idx=4, video_fps=0, 
                                 last_ts=120, now_ms=150)
        self.assertEqual(ts, 150)

    def test_camera_duplicate_timestamp(self):
        ts = calculate_timestamp(is_file=False, frame_idx=4, video_fps=0, 
                                 last_ts=150, now_ms=150)
        self.assertEqual(ts, 151)


