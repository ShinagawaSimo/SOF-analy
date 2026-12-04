import unittest

import numpy as np

from so_dedup.clustering.refinement import refine_clusters


class ClusterRefinementTest(unittest.TestCase):
    def setUp(self):
        self.scores = np.array([
            [1.00, 0.91, 0.90, 0.10],
            [0.91, 1.00, 0.10, 0.89],
            [0.90, 0.10, 1.00, 0.10],
            [0.10, 0.89, 0.10, 1.00],
        ])
        self.left = np.array([0, 0, 1])
        self.right = np.array([1, 2, 3])
        self.assignments = np.array([0, 0, 2, 3])

    def refine(self, **kwargs):
        return refine_clusters(self.assignments, self.left, self.right, self.scores[self.left, self.right],
                               lambda left, right: self.scores[left, right], 0.8, **kwargs)

    def test_replaces_greedy_pair_with_two_compatible_pairs(self):
        labels, stats = self.refine()
        np.testing.assert_array_equal(labels, [0, 1, 0, 1])
        np.testing.assert_array_equal(self.assignments, [0, 0, 2, 3])
        self.assertEqual(stats["accepted_repartitions"], 1)
        self.assertAlmostEqual(stats["margin_gain"], 0.08)

    def test_pair_scoring_budget_prevents_incomplete_repartition(self):
        labels, stats = self.refine(max_scored_pairs=5)
        np.testing.assert_array_equal(labels, self.assignments)
        self.assertEqual(stats["pairs_scored"], 0)
        self.assertGreater(stats["budget_deferred_proposals"], 0)


if __name__ == "__main__":
    unittest.main()
