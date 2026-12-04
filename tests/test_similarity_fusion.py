import unittest

import numpy as np

from so_dedup.similarity.lexical import prepare_pair_scorer
from so_dedup.similarity.fusion import FusionScorer, blend_scores, feature_weights, normalize_lexical, score_components
from so_dedup.similarity.weight_fit import fit_feature_weights, fit_lexical_weight
from so_dedup.retrieval.ranking import RankingFeatures


class FusionScorerTest(unittest.TestCase):
    def setUp(self):
        self.features = RankingFeatures([
            {"title": "find duplicate rows", "body": "identify duplicates", "tags": ["mysql"]},
            {"title": "delete duplicate rows", "body": "delete duplicates", "tags": ["mysql"]},
            {"title": "embedding only", "body": "different terms", "tags": []},
        ])
        self.embeddings = np.array([[2, 0], [0, 3], [-4, 0]], dtype=np.float32)
        self.fusion = FusionScorer(self.features, self.embeddings)

    def test_candidate_batch_and_on_demand_use_identical_scores(self):
        left = np.array([0, 0, 1, 2, 0])
        right = np.array([0, 2, 2, 1, 1])
        lexical, semantic = self.fusion.pair_components(left, right)
        baseline = prepare_pair_scorer(self.features)(left, right)
        np.testing.assert_array_equal(lexical, baseline)
        np.testing.assert_array_equal(semantic, [1, 0, 0.5, 0.5, 0.5])
        for weight in (0, 0.3, 0.5, 0.7, 1):
            with self.subTest(weight=weight):
                scorer = self.fusion.scorer(weight)
                expected = blend_scores(normalize_lexical(lexical), semantic, weight)
                np.testing.assert_array_equal(scorer(left, right), expected)
                np.testing.assert_array_equal(scorer(right, left), expected)
                np.testing.assert_array_equal(scorer(left[-1:], right[-1:]), expected[-1:])

    def test_invalid_embeddings_and_weights(self):
        for embeddings in (np.zeros((3, 2)), self.embeddings[:2], np.full((3, 2), np.nan)):
            with self.assertRaises(ValueError):
                FusionScorer(self.features, embeddings)
        for weight in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                self.fusion.scorer(weight)

    def test_independent_feature_scores_match_when_rescoring(self):
        left, right = np.array([0, 0, 2]), np.array([1, 2, 1])
        weights = feature_weights(0.75)
        expected = score_components(self.fusion.components(left, right), weights)
        scorer = self.fusion.feature_scorer(weights)
        np.testing.assert_array_equal(scorer(right, left), expected)
        np.testing.assert_array_equal(scorer(left[1:], right[1:]), expected[1:])


class FusionWeightTest(unittest.TestCase):
    def test_uninformative_channel_gets_zero_weight(self):
        scores = np.array([[0.2, 0.5], [0.3, 0.5], [0.7, 0.5], [0.8, 0.5]])
        weight, _ = fit_lexical_weight(scores, [False, False, True, True])
        self.assertEqual(weight, 1.0)
        weight, _ = fit_lexical_weight(scores[:, ::-1], [False, False, True, True])
        self.assertEqual(weight, 0.0)

    def test_shrinkage_keeps_anchor_without_a_signal(self):
        anchor = feature_weights(0.75)
        trained, _ = fit_feature_weights(np.full((4, 4), 0.5), [False, False, True, True], anchor)
        np.testing.assert_allclose(trained, anchor, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
