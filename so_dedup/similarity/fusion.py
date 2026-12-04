"""Blend symmetric lexical and embedding similarities for complete linkage."""

from functools import partial

import numpy as np
from numba import njit

from .lexical import _score_pairs, lexical_components, pair_scorer_inputs
from .profiles import RANKING_WEIGHTS


LEXICAL_MAXIMUM = np.float32(sum(RANKING_WEIGHTS[:3]))


def _weights(weight):
    weight = float(weight)
    if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("Lexical fusion weight must be between 0 and 1.")
    return np.float32(weight), np.float32(1.0 - weight)


def blend_scores(lexical, semantic, weight):
    """Mix already normalized lexical and semantic scores using float32."""
    lexical_weight, semantic_weight = _weights(weight)
    return lexical_weight * lexical + semantic_weight * semantic


def normalize_lexical(scores):
    return np.minimum(np.float32(1), scores / LEXICAL_MAXIMUM)


def feature_weights(lexical_weight):
    """Expand the existing lexical/semantic balance into four separate weights."""
    lexical, semantic = _weights(lexical_weight)
    original = np.asarray(RANKING_WEIGHTS[:3], dtype=np.float32)
    return np.r_[lexical * original / LEXICAL_MAXIMUM, semantic]


def score_components(values, weights):
    """Blend title, body, tag and semantic similarities in a fixed summation order."""
    scores = values[:, 0] * weights[0]
    for index, weight in enumerate(weights[1:], 1):
        scores += values[:, index] * weight
    return scores


@njit(cache=True, inline="always")
def _semantic_similarity(embeddings, left, right):
    cosine = np.float32(0)
    for column in range(embeddings.shape[1]):
        cosine += embeddings[left, column] * embeddings[right, column]
    cosine = min(np.float32(1), max(np.float32(-1), cosine))
    return np.float32(0.5) + np.float32(0.5) * cosine


@njit(cache=True)
def _semantic_scores(embeddings, left, right):
    scores = np.empty(len(left), dtype=np.float32)
    for index, (first, second) in enumerate(zip(left, right)):
        scores[index] = _semantic_similarity(embeddings, first, second)
    return scores


@njit(cache=True)
def _fused_scores(title, body, tags, tag_weights, lexical_weights, embeddings,
                  lexical_weight, semantic_weight, left, right):
    if len(left) != len(right):
        raise ValueError("Left and right offsets must describe the same number of pairs.")
    if lexical_weight == 0:
        return _semantic_scores(embeddings, left, right)
    lexical_scores = _score_pairs(title, body, tags, tag_weights, lexical_weights, left, right)
    if semantic_weight == 0:
        return np.minimum(np.float32(1), lexical_scores / LEXICAL_MAXIMUM)
    for index, (first, second) in enumerate(zip(left, right)):
        lexical = min(np.float32(1), lexical_scores[index] / LEXICAL_MAXIMUM)
        semantic = _semantic_similarity(embeddings, first, second)
        lexical_scores[index] = lexical_weight * lexical + semantic_weight * semantic
    return lexical_scores


class FusionScorer:
    """Prepare one reusable representation for candidate and on-demand pairs."""

    def __init__(self, features, embeddings):
        embeddings = np.asarray(embeddings, dtype=np.float32, order="C")
        if embeddings.ndim != 2 or embeddings.shape[0] != features.title.shape[0] or not embeddings.shape[1]:
            raise ValueError("Embeddings must have one nonempty vector per indexed question.")
        norms = np.linalg.norm(embeddings, axis=1)
        if np.any(norms <= 0) or not np.all(np.isfinite(norms)):
            raise ValueError("Semantic embeddings must have finite, nonzero norms.")
        self._embeddings = embeddings / norms[:, None]
        self._lexical_inputs = pair_scorer_inputs(features)
        self.lexical_scorer = partial(_score_pairs, *self._lexical_inputs)

    def pair_components(self, left, right):
        """Return original lexical scores and shifted cosine for paired offsets."""
        if len(left) != len(right):
            raise ValueError("Left and right offsets must describe the same number of pairs.")
        return self.lexical_scorer(left, right), _semantic_scores(self._embeddings, left, right)

    def scorer(self, weight):
        """Bind a lexical weight to the batch-scoring interface of complete linkage."""
        lexical_weight, semantic_weight = _weights(weight)
        return partial(_fused_scores, *self._lexical_inputs, self._embeddings, lexical_weight, semantic_weight)

    def components(self, left, right):
        """Return independent title, body, tag and semantic similarities."""
        if len(left) != len(right):
            raise ValueError("Left and right offsets must describe the same number of pairs.")
        lexical = lexical_components(*self._lexical_inputs[:-1], left, right)
        return np.column_stack((lexical, _semantic_scores(self._embeddings, left, right)))

    def feature_scorer(self, weights):
        weights = np.asarray(weights, dtype=np.float32)
        if weights.shape != (4,) or not np.all(np.isfinite(weights)) or (weights < 0).any() or not np.isclose(weights.sum(), 1):
            raise ValueError("Expected four nonnegative feature weights that sum to one.")

        def score(left, right):
            return score_components(self.components(left, right), weights)

        return score
