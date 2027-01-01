"""Run with python3 scripts/test-frame-work.py."""

import runpy
import unittest
from pathlib import Path

work = runpy.run_path(str(Path(__file__).with_name("frame-work.py")))


class FrameWork(unittest.TestCase):
    def test_only_late_intervals_count_and_waits_are_separate(self):
        # Guest execution and replay overlap. Wait counters can be large
        # even when both execution counters fit within budget.
        rows = [
            (16667, 1, 18000, 0, 18000, 0, 0, 0, 0),
            (20000, 2, 16668, 0, 16668, 0, 0, 0, 0),
            (20000, 3, 16667, 0, 16668, 0, 0, 0, 0),
            (20000, 4, 16668, 0, 16667, 0, 0, 0, 0),
            (20000, 5, 1000, 18000, 1000, 18000, 18000, 0, 0),
        ]
        groups = work["budget_groups"](rows)
        self.assertEqual(groups, {
            "Both": [rows[1]],
            "Replay only": [rows[2]],
            "Guest only": [rows[3]],
            "Neither": [rows[4]],
        })

    def test_counter_deltas_and_reset(self):
        log = [
            "frame-work 5 100 7 12 44 11 30 1 2 3 4",
            "frame-work 6 20100 7 40 45 14 17030 4 5 6 8",
            "frame-work 7 40100 7 50 46 15 0 5 6 7 9",
        ]
        rows = list(work["intervals"](log, 5, 6))
        self.assertEqual(rows, [(20000, 28, 1, 3, 17000, 3, 3, 3, 4)])
        self.assertEqual(work["budget_groups"](rows)["Replay only"], rows)
        with self.assertRaisesRegex(ValueError, "counter reset at 7"):
            list(work["intervals"](log, 5, 7))


if __name__ == "__main__":
    unittest.main()
