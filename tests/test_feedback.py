"""Tests for feedback.py (Case F). Standard library only.

Run from the repository root:  python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import feedback


class TestFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = feedback.run()
        cls.greedy = cls.results["greedy leaderboard"]
        cls.exploration = cls.results["exploration"]
        cls.uniform = cls.results["uniform exposure"]
        cls.no_feedback = cls.results["greedy, no feedback"]

    def test_same_early_leader_across_arms(self):
        # Paired seeds: the first period is identical in every arm, so
        # the wrong-early-leader rate must match exactly. Differences
        # afterwards are the policy, not different luck.
        rates = {row["wrong_early_leader_rate"]
                 for row in self.results.values()}
        self.assertEqual(len(rates), 1)
        self.assertGreater(self.greedy["wrong_early_leader_rate"], 0.1)

    def test_greedy_exposure_manufactures_spread(self):
        initial_spread = max(feedback.THETA_INITIAL) - min(
            feedback.THETA_INITIAL)
        self.assertAlmostEqual(self.uniform["spread"], initial_spread)
        self.assertGreater(self.greedy["spread"], 3 * initial_spread)
        self.assertGreater(self.exploration["spread"], initial_spread)
        self.assertLess(self.exploration["spread"], self.greedy["spread"])
        self.assertGreater(self.greedy["manufactured_gain"], 0.5)

    def test_no_feedback_ablation_is_inert(self):
        # Greedy exposure allocation alone, without preference
        # formation, changes nothing: identical to uniform exposure.
        self.assertAlmostEqual(self.no_feedback["spread"],
                               self.uniform["spread"])
        self.assertAlmostEqual(self.no_feedback["mae_counterfactual"],
                               self.uniform["mae_counterfactual"])
        self.assertEqual(self.no_feedback["manufactured_gain"], 0.0)

    def test_fit_is_calibrated_for_manufactured_present_not_counterfactual(self):
        # The final BT fit tracks current (manufactured) strengths about
        # as well under greedy exposure as under uniform exposure, but
        # is far from the uniform-exposure counterfactual.
        self.assertLess(self.greedy["mae_current"],
                        self.uniform["mae_current"] + 0.03)
        self.assertGreater(self.greedy["mae_counterfactual"],
                           4 * self.uniform["mae_counterfactual"])
        self.assertGreater(self.exploration["mae_counterfactual"],
                           self.uniform["mae_counterfactual"])
        self.assertLess(self.exploration["mae_counterfactual"],
                        self.greedy["mae_counterfactual"])

    def test_wrong_early_leader_locks_in_only_with_feedback(self):
        self.assertEqual(self.uniform["wrong_early_leader_became_top"], 0.0)
        self.assertEqual(
            self.no_feedback["wrong_early_leader_became_top"], 0.0)
        self.assertGreater(self.greedy["wrong_early_leader_became_top"], 0.3)
        self.assertLess(self.exploration["wrong_early_leader_became_top"],
                        self.greedy["wrong_early_leader_became_top"])

    def test_deterministic(self):
        first = feedback.run(replications=5)
        second = feedback.run(replications=5)
        self.assertEqual(first["greedy leaderboard"]["spread"],
                         second["greedy leaderboard"]["spread"])


if __name__ == "__main__":
    unittest.main()
