"""Tests for shelf_life.py (Case G). Standard library only.

Run from the repository root:  python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import shelf_life


class TestShelfLife(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Fewer replications than the headline run; ordering claims
        # below hold with wide margins at this size.
        cls.results = shelf_life.run(replications=12)

    def test_no_drift_never_expires(self):
        self.assertIsNone(shelf_life.shelf_life(0.0))
        self.assertEqual(
            shelf_life.calibration_error(
                shelf_life.THETA_START, shelf_life.true_theta_at(50, 0.0)
            ),
            0.0,
        )

    def test_shelf_life_scales_inverse_to_rate(self):
        lives = {rate: shelf_life.shelf_life(rate)
                 for rate in (0.01, 0.03, 0.06, 0.12)}
        self.assertEqual(lives, {0.01: 31, 0.03: 11, 0.06: 6, 0.12: 3})
        # Cumulative drift at expiry is roughly constant across rates.
        for rate, life in lives.items():
            self.assertGreater(rate * life, 0.25)
            self.assertLess(rate * life, 0.45)

    def test_variance_cost_at_zero_drift(self):
        est = self.results["estimators"][0.0]
        self.assertLess(est["static"]["mae_mean"], est["recency"]["mae_mean"])
        self.assertLess(est["recency"]["mae_mean"], est["rolling"]["mae_mean"])
        # The premium is large, not a rounding difference.
        self.assertGreater(
            est["rolling"]["mae_mean"], 1.8 * est["static"]["mae_mean"]
        )

    def test_currency_pays_once_drift_is_real(self):
        slow = self.results["estimators"][0.01]
        self.assertLess(slow["recency"]["mae_mean"], slow["static"]["mae_mean"])
        fast = self.results["estimators"][0.12]
        self.assertLess(fast["rolling"]["mae_mean"], fast["recency"]["mae_mean"])
        self.assertLess(fast["recency"]["mae_mean"], fast["static"]["mae_mean"])
        self.assertGreater(fast["static"]["mae_mean"], 0.5)

    def test_deterministic(self):
        again = shelf_life.run(replications=2)
        first = shelf_life.run(replications=2)
        self.assertEqual(again, first)


if __name__ == "__main__":
    unittest.main()
