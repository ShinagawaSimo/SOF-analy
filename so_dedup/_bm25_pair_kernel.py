"""Sparse row comparisons for small on-demand clustering batches."""

from functools import partial

import numpy as np
from numba import njit

from .bm25_rerank import FEATURE_WEIGHTS


@njit(cache=True, inline="always")
def _row_dot(matrix, left, right):
    positions, offsets, values = matrix
    a, a_end = positions[left], positions[left + 1]
    b, b_end = positions[right], positions[right + 1]
    result = np.float32(0)
    while a < a_end and b < b_end:
        if offsets[a] < offsets[b]:
            a += 1
        elif offsets[b] < offsets[a]:
            b += 1
        else:
            result += values[a] * values[b]
            a += 1
            b += 1
    return result


@njit(cache=True)
def _score_pairs(title, body, tags, tag_weights, weights, left, right):
    scores = np.empty(len(left), dtype=np.float32)
    for index, (a, b) in enumerate(zip(left, right)):
        shared = _row_dot(tags, a, b)
        union = tag_weights[a] + tag_weights[b] - shared
        tag_score = shared / union if union > 0 else np.float32(0)
        scores[index] = weights[0] * _row_dot(title, a, b) + weights[1] * _row_dot(body, a, b) + weights[2] * tag_score
    return scores


def prepare_pair_scorer(features):
    matrices = []
    for matrix in (features.title, features.body, features.tags):
        sorted_matrix = matrix.sorted_indices() if not matrix.has_sorted_indices else matrix
        matrices.append((sorted_matrix.indptr, sorted_matrix.indices, sorted_matrix.data))
    return partial(_score_pairs, *matrices, features.tag_weights, np.asarray(FEATURE_WEIGHTS[:3], dtype=np.float32))
