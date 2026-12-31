"""Tests for exposure.py (Case E). Standard library only.

Run from the repository root:  python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import exposure


class TestExposure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = exposure.run()
        cls.dense = cls.results[exposure.CROSS_SHARES[0]]
        cls.sparse = cls.results[exposure.CROSS_SHARES[-1]]

    def test_pair_selection_alone_does_not_bias_offset(self):
        # Unlike Case B's unlogged position boost, selecting which pairs
        # are compared leaves the naive offset centred on the truth.
        for row in self.results.values():
            self.assertAlmostEqual(
                row["estimators"]["naive BT"]["mean_offset"],
                exposure.TRUE_OFFSET, delta=0.1)

    def test_sparse_graph_destroys_identification_not_the_mean(self):
        dense_sd = self.dense["estimators"]["naive BT"]["offset_sd"]
        sparse_sd = self.sparse["estimators"]["naive BT"]["offset_sd"]
        self.assertGreater(sparse_sd, 5 * dense_sd)
        self.assertGreater(
            self.sparse["estimators"]["naive BT"]["sign_flip_rate"], 0.0)
        self.assertLess(
            self.sparse["estimators"]["naive BT"]["cross_ranking_accuracy"],
            self.dense["estimators"]["naive BT"]["cross_ranking_accuracy"])

    def test_fisher_se_predicts_empirical_sd(self):
        # The graph alone, before any outcomes, says how uncertain the
        # offset is; the empirical SD across seeds should agree roughly.
        for row in self.results.values():
            empirical = row["estimators"]["naive BT"]["offset_sd"]
            self.assertAlmostEqual(row["offset_se"], empirical,
                                   delta=0.35 * empirical + 0.02)

    def test_ipw_cannot_create_information(self):
        # Reweighting sparse cross edges collapses effective sample size
        # and does not beat naive BT on ranking or calibration.
        self.assertLess(self.sparse["ipw_ess"], 0.05 * exposure.N_COMPARISONS)
        self.assertLess(
            self.sparse["estimators"]["IPW BT"]["cross_ranking_accuracy"],
            self.sparse["estimators"]["naive BT"]["cross_ranking_accuracy"])
        self.assertGreater(
            self.sparse["estimators"]["IPW BT"]["calibration_error"],
            self.sparse["estimators"]["naive BT"]["calibration_error"])

    def test_ridge_trades_variance_for_bias(self):
        sparse_ridge = self.sparse["estimators"]["ridge BT"]
        sparse_naive = self.sparse["estimators"]["naive BT"]
        self.assertLess(sparse_ridge["offset_sd"], sparse_naive["offset_sd"])
        self.assertLess(sparse_ridge["mean_offset"], exposure.TRUE_OFFSET - 0.1)
        dense_ridge = self.dense["estimators"]["ridge BT"]
        dense_naive = self.dense["estimators"]["naive BT"]
        self.assertGreaterEqual(dense_ridge["offset_mae"],
                                dense_naive["offset_mae"])

    def test_deterministic(self):
        first = exposure.run(replications=3)
        second = exposure.run(replications=3)
        share = exposure.CROSS_SHARES[-1]
        self.assertEqual(
            first[share]["estimators"]["naive BT"]["mean_offset"],
            second[share]["estimators"]["naive BT"]["mean_offset"])


if __name__ == "__main__":
    unittest.main()
