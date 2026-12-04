"""Candidate-constrained complete-link clustering with on-demand pair scoring."""

from collections import OrderedDict
from heapq import heappop, heappush

import numpy as np


_PAIR_BATCH = 4_096
_CACHE_SIZE = 65_536


def unique_edges(ranking):
    """Return packed pair keys and undirected offsets from directed rankings."""
    size, width = ranking.shape
    rows = np.repeat(np.arange(size, dtype=np.int64), width)
    columns = ranking.ravel()
    valid = columns >= 0
    rows, columns = rows[valid], columns[valid]
    codes = np.unique(np.minimum(rows, columns) * size + np.maximum(rows, columns))
    return codes, codes // size, codes % size


class _CrossScores:
    def __init__(self, size, codes, scores, score_pairs, threshold, budget):
        self.size = size
        self.codes = codes
        self.scores = scores
        self.score_pairs = score_pairs
        self.threshold = threshold
        self.budget = budget
        self.extra_pairs = 0
        self.cache = OrderedDict()

    def minimum(self, first, second):
        """Return a cross-cluster minimum, or None when the budget runs out."""
        lowest = np.inf
        width = len(second)
        count = len(first) * width
        for begin in range(0, count, _PAIR_BATCH):
            offsets = np.arange(begin, min(begin + _PAIR_BATCH, count))
            a, b = first[offsets // width], second[offsets % width]
            left, right = np.minimum(a, b), np.maximum(a, b)
            codes = left * self.size + right
            positions = np.searchsorted(self.codes, codes)
            positions = np.minimum(positions, len(self.codes) - 1)
            found = self.codes[positions] == codes
            lowest = min(lowest, self.scores[positions[found]].min(initial=np.inf))
            if lowest < self.threshold:
                return lowest

            missing = []
            for position in np.flatnonzero(~found):
                code = int(codes[position])
                cached = self.cache.get(code)
                if cached is None:
                    missing.append(position)
                else:
                    self.cache.move_to_end(code)
                    lowest = min(lowest, cached)
            if lowest < self.threshold:
                return lowest
            if missing:
                if self.budget is not None and self.extra_pairs + len(missing) > self.budget:
                    return None
                extra = np.asarray(self.score_pairs(left[missing], right[missing]), dtype=np.float64)
                if extra.shape != (len(missing),) or not np.all(np.isfinite(extra)):
                    raise ValueError("score_pairs must return one finite score for each requested pair")
                self.extra_pairs += len(missing)
                for code, score in zip(codes[missing], extra, strict=True):
                    self.cache[int(code)] = float(score)
                while len(self.cache) > _CACHE_SIZE:
                    self.cache.popitem(last=False)
                lowest = min(lowest, extra.min())
                if lowest < self.threshold:
                    return lowest
        return lowest


def complete_link(size, left, right, candidate_scores, score_pairs, threshold, *, max_extra_pairs=None):
    """Merge the feasible cluster pair with the highest minimum similarity.

    An original candidate edge must connect the two clusters. Pass unique
    undirected pairs and a symmetric score_pairs(left, right) callback using
    the same scoring function as candidate_scores. Missing scores are computed
    before merging. A budget can postpone merges that lack sufficient scores.

    Returns a cluster-label array and counters. Each label is the smallest
    document offset in that cluster.
    """
    left, right, scores = np.asarray(left), np.asarray(right), np.asarray(candidate_scores, dtype=np.float64)
    if size < 0 or not np.isfinite(threshold) or (max_extra_pairs is not None and max_extra_pairs < 0):
        raise ValueError("Expected a nonnegative size and budget, and a finite threshold")
    if left.ndim != 1 or left.shape != right.shape or left.shape != scores.shape:
        raise ValueError("Expected equally sized one-dimensional edge arrays")
    stats = {"candidate_edges": len(scores), "eligible_edges": 0, "merges": 0,
             "extra_pairs_scored": 0, "rejected_merges": 0, "budget_deferred_merges": 0}
    if not len(scores):
        return np.arange(size, dtype=np.int64), stats
    if (not np.issubdtype(left.dtype, np.integer) or not np.issubdtype(right.dtype, np.integer)
            or np.any((left < 0) | (left >= size) | (right < 0) | (right >= size) | (left == right))
            or not np.all(np.isfinite(scores))):
        raise ValueError("Expected valid distinct document offsets and finite candidate scores")

    first = np.minimum(left, right).astype(np.int64, copy=False)
    second = np.maximum(left, right).astype(np.int64, copy=False)
    codes = first * size + second
    code_order = np.argsort(codes)
    sorted_codes = codes[code_order]
    if np.any(sorted_codes[1:] == sorted_codes[:-1]):
        raise ValueError("Candidate pairs must be unique")
    cross_scores = _CrossScores(size, sorted_codes, scores[code_order], score_pairs, threshold, max_extra_pairs)
    eligible = np.flatnonzero(scores >= threshold)
    seed_order = eligible[np.lexsort((second[eligible], first[eligible], -scores[eligible]))]
    stats["eligible_edges"] = len(seed_order)

    parents = list(range(2 * size - 1))
    merged_members = []
    # Entries in this heap carry exact similarities for the stated cluster IDs.
    # After a merge, the previous similarity is an upper bound for the replacement.
    pending = []
    checked = set()

    def root(offset):
        while parents[offset] != offset:
            parents[offset] = parents[parents[offset]]
            offset = parents[offset]
        return offset

    def members(cluster):
        return np.asarray([cluster], dtype=np.int64) if cluster < size else merged_members[cluster - size]

    seed = 0
    next_edge = None
    while seed < len(seed_order) or next_edge is not None or pending:
        if next_edge is None and seed < len(seed_order):
            index = seed_order[seed]
            next_edge = (-scores[index], int(first[index]), int(second[index]))
            seed += 1
        if pending and (next_edge is None or pending[0][:3] <= next_edge):
            negative_bound, a, b, old_first, old_second = heappop(pending)
        else:
            negative_bound, a, b = next_edge
            next_edge = None
            old_first, old_second = a, b

        cluster_first, cluster_second = sorted((root(a), root(b)))
        if cluster_first == cluster_second:
            continue
        bound = -negative_bound
        if (cluster_first, cluster_second) != (old_first, old_second):
            key = cluster_first * (2 * size) + cluster_second
            if key in checked:
                continue
            checked.add(key)
            minimum = cross_scores.minimum(members(cluster_first), members(cluster_second))
            if minimum is None:
                stats["budget_deferred_merges"] += 1
                continue
            if minimum < threshold:
                stats["rejected_merges"] += 1
                continue
            if minimum < bound:
                heappush(pending, (-minimum, a, b, cluster_first, cluster_second))
                continue

        replacement = size + len(merged_members)
        combined = np.concatenate((members(cluster_first), members(cluster_second)))
        merged_members.append(combined)
        parents[cluster_first] = parents[cluster_second] = replacement
        for cluster in (cluster_first, cluster_second):
            if cluster >= size:
                merged_members[cluster - size] = None
        stats["merges"] += 1

    labels = np.arange(size, dtype=np.int64)
    for group in merged_members:
        if group is not None:
            labels[group] = group.min()
    stats["extra_pairs_scored"] = cross_scores.extra_pairs
    return labels, stats
