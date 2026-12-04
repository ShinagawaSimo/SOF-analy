"""Improve a complete-link partition within bounded local neighborhoods."""

import numpy as np
from numba import njit


@njit(cache=True)
def _maximum_clique_partition(margins):
    """Return the highest-scoring partition of a small pair-margin matrix."""
    size = len(margins)
    limit = 1 << size
    vertices = np.zeros(limit, dtype=np.int64)
    neighbors = np.zeros(size, dtype=np.int64)
    for first in range(size):
        vertices[1 << first] = first
        for second in range(size):
            if margins[first, second] >= 0:
                neighbors[first] |= 1 << second

    clique_scores = np.full(limit, -np.inf)
    clique_scores[0] = 0.0
    best_scores = np.zeros(limit)
    best_groups = np.zeros(limit, dtype=np.int64)
    for subset in range(1, limit):
        pivot = subset & -subset
        first = vertices[pivot]
        remaining = subset ^ pivot
        adjacent = remaining & neighbors[first]
        if adjacent == remaining and np.isfinite(clique_scores[remaining]):
            score = clique_scores[remaining]
            members = remaining
            while members:
                member = members & -members
                score += margins[first, vertices[member]]
                members ^= member
            clique_scores[subset] = score
            best_scores[subset] = score
            best_groups[subset] = subset
            continue

        best_scores[subset] = best_scores[remaining]
        best_groups[subset] = pivot
        additional = adjacent
        while additional:
            cluster = pivot | additional
            score = clique_scores[cluster] + best_scores[remaining ^ additional]
            if score > best_scores[subset]:
                best_scores[subset] = score
                best_groups[subset] = cluster
            additional = (additional - 1) & adjacent

    assignments = np.arange(size)
    subset = limit - 1
    while subset:
        cluster = best_groups[subset]
        representative = vertices[cluster & -cluster]
        members = cluster
        while members:
            member = members & -members
            assignments[vertices[member]] = representative
            members ^= member
        subset ^= cluster
    return assignments, best_scores[-1]


def _best_neighbor(document, excluded, capacity, groups, assignments, offsets, neighbors, scores):
    for position in range(offsets[document], offsets[document + 1]):
        group = int(assignments[neighbors[position]])
        if group not in excluded and len(groups[group]) <= capacity:
            return float(scores[position]), group
    return None


def refine_clusters(assignments, left, right, candidate_scores, score_pairs, threshold, *,
                    max_proposals=20_000, max_scored_pairs=250_000, max_neighborhood_size=12):
    """Repartition neighboring clusters when the sum of pair margins increases.

    The initial partition must satisfy complete linkage at the supplied threshold.
    Candidate edges prioritize neighborhoods. The same symmetric scorer scores
    every pair in each inspected neighborhood. The optional third cluster lets
    the search replace one strong pair with two independently compatible pairs.
    """
    assignments, left, right = (np.asarray(values) for values in (assignments, left, right))
    scores = np.asarray(candidate_scores)
    if assignments.ndim != 1 or not np.issubdtype(assignments.dtype, np.integer):
        raise ValueError("Expected a one-dimensional array of integer cluster assignments")
    if left.ndim != 1 or left.shape != right.shape or left.shape != scores.shape:
        raise ValueError("Expected equally sized one-dimensional edge arrays")
    if (not np.issubdtype(left.dtype, np.integer) or not np.issubdtype(right.dtype, np.integer)
            or np.any((left < 0) | (right < 0) | (left >= len(assignments)) | (right >= len(assignments)))):
        raise ValueError("Expected valid document offsets")
    if (not np.isfinite(threshold) or not np.all(np.isfinite(scores)) or max_proposals < 0
            or max_scored_pairs < 0 or not 2 <= max_neighborhood_size <= 16):
        raise ValueError("Expected finite scores, nonnegative budgets and a neighborhood size from 2 to 16")

    stats = {"proposals_evaluated": 0, "pairs_scored": 0, "accepted_repartitions": 0,
             "margin_gain": 0.0, "oversized_proposals": 0, "budget_deferred_proposals": 0}
    groups = {}
    for offset, group in enumerate(assignments):
        groups.setdefault(int(group), []).append(offset)
    if not groups:
        return assignments.copy(), stats
    next_group = max(groups) + 1
    active_groups = assignments.astype(np.int64, copy=True)

    eligible = np.flatnonzero((scores >= threshold) & (left != right))
    priority = eligible[np.lexsort((right[eligible], left[eligible], -scores[eligible]))]
    sources = np.concatenate((left[priority], right[priority]))
    targets = np.concatenate((right[priority], left[priority]))
    directed_scores = np.tile(scores[priority], 2)
    by_document = np.lexsort((targets, -directed_scores, sources))
    offsets = np.concatenate(([0], np.bincount(sources.astype(np.int64), minlength=len(assignments)).cumsum()))
    neighbors = targets[by_document]
    neighbor_scores = directed_scores[by_document]
    visited = set()

    for edge in priority:
        if stats["proposals_evaluated"] >= max_proposals or stats["pairs_scored"] >= max_scored_pairs:
            break
        first, second = int(left[edge]), int(right[edge])
        group_pair = tuple(sorted((int(active_groups[first]), int(active_groups[second]))))
        if group_pair[0] == group_pair[1] or group_pair in visited:
            continue
        visited.add(group_pair)
        size = sum(len(groups[group]) for group in group_pair)
        if size > max_neighborhood_size:
            stats["oversized_proposals"] += 1
            continue
        capacity = max_neighborhood_size - size
        alternatives = []
        if capacity:
            for group in group_pair:
                for document in groups[group]:
                    alternative = _best_neighbor(document, group_pair, capacity, groups, active_groups,
                                                 offsets, neighbors, neighbor_scores)
                    if alternative is not None:
                        alternatives.append(alternative)
        third = max(alternatives, default=None, key=lambda option: (option[0], -option[1]))
        neighborhood = group_pair if third is None else group_pair + (third[1],)
        documents = np.array(sorted(member for group in neighborhood for member in groups[group]), dtype=np.int64)
        local_first, local_second = np.triu_indices(len(documents), 1)
        pair_count = len(local_first)
        if stats["pairs_scored"] + pair_count > max_scored_pairs:
            stats["budget_deferred_proposals"] += 1
            continue

        local_scores = np.asarray(score_pairs(documents[local_first], documents[local_second]), dtype=np.float64)
        if local_scores.shape != (pair_count,) or not np.all(np.isfinite(local_scores)):
            raise ValueError("score_pairs must return one finite score per requested pair")
        margins = local_scores - threshold
        old_membership = active_groups[documents]
        together = old_membership[local_first] == old_membership[local_second]
        if np.any(margins[together] < 0):
            raise ValueError("The initial clusters must satisfy complete linkage with the supplied scorer")
        matrix = np.zeros((len(documents), len(documents)))
        matrix[local_first, local_second] = margins
        matrix[local_second, local_first] = margins
        partition, objective = _maximum_clique_partition(matrix)
        old_objective = margins[together].sum()
        stats["proposals_evaluated"] += 1
        stats["pairs_scored"] += pair_count
        if objective <= old_objective + 1e-12:
            continue

        for group in neighborhood:
            del groups[group]
        for representative in np.unique(partition):
            members = documents[partition == representative]
            active_groups[members] = next_group
            groups[next_group] = members.tolist()
            next_group += 1
        stats["accepted_repartitions"] += 1
        stats["margin_gain"] += float(objective - old_objective)

    result = np.empty(len(active_groups), dtype=np.int64)
    for members in groups.values():
        result[members] = min(members)
    return result, stats
