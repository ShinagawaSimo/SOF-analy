import json
import unittest

import numpy as np

from so_dedup.clustering.complete_link import complete_link
from so_dedup.metrics import Label


class CompleteLinkTest(unittest.TestCase):
    def test_cluster_metrics_serialize_test_labels(self):
        from so_dedup.clustering.partition import cluster_metrics

        labels = [Label(10, 20, True, "test", "", "")]
        result = cluster_metrics(np.array([10, 20]), np.array([0, 0], dtype=np.int32), labels)
        self.assertEqual(json.loads(json.dumps(result))["test"]["tp"], 1)

    def test_missing_cross_pair_controls_bridge(self):
        for fallback_score, budget, expected in (
            (0.2, None, [0, 0, 2]), (0.9, None, [0, 0, 0]), (0.9, 0, [0, 0, 2]),
        ):
            with self.subTest(fallback_score=fallback_score, budget=budget):
                def score_pairs(left, right):
                    np.testing.assert_array_equal(left, [0])
                    np.testing.assert_array_equal(right, [2])
                    return np.array([fallback_score])

                labels, stats = complete_link(3, [0, 1], [1, 2], [0.9, 0.8], score_pairs, 0.7,
                                              max_extra_pairs=budget)
                np.testing.assert_array_equal(labels, expected)
                self.assertEqual(stats["extra_pairs_scored"], int(budget != 0))
                self.assertEqual(stats["budget_deferred_merges"], int(budget == 0))


class PruningTest(unittest.TestCase):
    def test_exact_ranking_with_score_ties_and_empty_query(self):
        from scipy.sparse import csr_matrix

        from so_dedup.retrieval.pruning import pruned_top_k

        queries = csr_matrix([[1, 1], [0, 0], [0, 2], [1, 0], [1, 1]], dtype=np.float32)
        postings = csr_matrix([[1, 1, 1, 1, 0], [2, 2, 2, 0, 0]], dtype=np.float32)
        expected = [[1, 2], [-1, -1], [0, 1], [0, 1], [0, 1]]
        for block in (1, 2, 3, 5):
            with self.subTest(block=block):
                actual = pruned_top_k(queries, postings, 2, block_size=block)
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
