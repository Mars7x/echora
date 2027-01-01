"""Run with python3 scripts/test-replay-gaps.py."""

import runpy
import unittest
from pathlib import Path

analyze = runpy.run_path(str(Path(__file__).with_name("replay-gaps.py")))["analyze"]


class ReplayGaps(unittest.TestCase):
    def test_nested_and_parallel_work(self):
        # Timeline rows arrive in completion order, not start order.
        lines = """9 replay 100 200
9 replay-lock-wait 150 250
1 gpu-wait-before-call 300 400
1 nvnSyncWait 275 425
2 guest 450 500
1 guest-with-recorder 250 550
1 guest 250 550
85 guest 0 600
0 present_41 600 600
9 replay 650 700
9 replay 710 800
0 present_42 900 900"""
        count, times = analyze(lines.splitlines(), {1, 2}, 400)
        self.assertEqual(count, 2)
        self.assertEqual(times["all gaps"], 610)
        self.assertEqual(times["interior"], 400)
        self.assertEqual(times["prewait"], 100)
        self.assertEqual(times["other NVN"], 50)
        self.assertEqual(times["parallel"], 50)
        self.assertEqual(times["solo"], 100)
        self.assertEqual(times["solo with recorder"], 100)
        self.assertEqual(times["no foreground run"], 100)
        self.assertEqual(analyze(lines.splitlines(), {1}, 401)[1]["interior"], 0)

    def test_missing_present(self):
        with self.assertRaises(ValueError):
            analyze(["9 replay 1 2", "0 present_1 3 3", "0 present_3 4 4"], {1}, 1)


if __name__ == "__main__":
    unittest.main()
