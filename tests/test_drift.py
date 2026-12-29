"""Tests for drift.py (Case C). Standard library only.

Run from the repository root:  python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import drift


class TestDrift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = drift.run()

    def test_truth_reverses(self):
        self.assertEqual(drift.true_theta(0), drift.THETA_START)
        self.assertEqual(drift.true_theta(drift.N_PERIODS - 1),
                         drift.THETA_END)

    def test_static_fit_is_stale(self):
        # Pooled over a symmetric reversal, the static fit collapses
        # toward zero and is far from the current truth.
        static = self.results["static (all 20 periods pooled)"]
        self.assertGreater(static["mae"], 0.6)
        self.assertTrue(all(abs(t) < 0.1 for t in static["theta"]))

    def test_currency_beats_sample_size(self):
        static = self.results["static (all 20 periods pooled)"]
        recency = self.results["recency-weighted (half-life 4)"]
        rolling = self.results["rolling window (last 4 periods)"]
        self.assertLess(rolling["mae"], recency["mae"])
        self.assertLess(recency["mae"], static["mae"])
        self.assertLess(rolling["log_loss"], recency["log_loss"])
        self.assertLess(recency["log_loss"], static["log_loss"])

    def test_rolling_window_recovers_current_ranking(self):
        rolling = self.results["rolling window (last 4 periods)"]
        self.assertLess(rolling["mae"], 0.2)
        ranked = sorted(range(drift.N_ITEMS),
                        key=lambda k: rolling["theta"][k], reverse=True)
        self.assertEqual(ranked, [4, 3, 2, 1, 0])

    def test_deterministic(self):
        again = drift.run()
        for name in ("static (all 20 periods pooled)",
                     "rolling window (last 4 periods)"):
            self.assertEqual(self.results[name]["theta"],
                             again[name]["theta"])


if __name__ == "__main__":
    unittest.main()
