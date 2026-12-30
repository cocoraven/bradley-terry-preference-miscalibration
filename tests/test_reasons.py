"""Tests for reasons.py (Case D). Standard library only.

Run from the repository root:  python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import reasons


class TestReasons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = reasons.run()
        cls.small = cls.results["by_train_size"][300]
        cls.large = cls.results["by_train_size"][12000]

    def test_reasons_genuinely_disagree_and_cycle(self):
        self.assertGreater(self.results["reason_disagreement"], 0.3)
        mass, cycles, triples = self.results["cycle_mass"]
        self.assertGreater(cycles, 0)
        self.assertAlmostEqual(mass, cycles / triples)

    def test_reason_aware_beats_scalar_on_held_out(self):
        for scores in (self.small, self.large):
            self.assertLess(scores["reason-aware BT"]["log_loss"],
                            scores["scalar BT"]["log_loss"] - 0.05)
            self.assertGreater(scores["reason-aware BT"]["accuracy"],
                               scores["scalar BT"]["accuracy"])

    def test_gain_is_information_not_capacity(self):
        # Same parameter count, permuted labels: no gain over scalar BT,
        # and clearly worse when data is thin.
        self.assertGreater(self.small["shuffled reasons"]["log_loss"],
                           self.small["scalar BT"]["log_loss"])
        self.assertGreater(self.large["shuffled reasons"]["log_loss"],
                           self.large["reason-aware BT"]["log_loss"] + 0.05)

    def test_advantage_shrinks_with_less_data(self):
        small_gain = (self.small["scalar BT"]["log_loss"]
                      - self.small["reason-aware BT"]["log_loss"])
        large_gain = (self.large["scalar BT"]["log_loss"]
                      - self.large["reason-aware BT"]["log_loss"])
        self.assertLess(small_gain, large_gain)

    def test_deterministic(self):
        again = reasons.run()
        self.assertEqual(
            self.large["reason-aware BT"]["log_loss"],
            again["by_train_size"][12000]["reason-aware BT"]["log_loss"])


if __name__ == "__main__":
    unittest.main()
