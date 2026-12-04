"""Score the BM25 graph and compare complete linkage with connected components."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..similarity.lexical import prepare_pair_scorer
from .complete_link import complete_link, unique_edges
from ..metrics import classification


def cluster_metrics(ids, representatives, labels):
    counts = np.unique(representatives, return_counts=True)[1]
    test = [label for label in labels if label.split == "test"]
    offsets = {int(identifier): index for index, identifier in enumerate(ids)}
    return {"total": len(counts), "multi_member": int(np.count_nonzero(counts > 1)),
            "largest": int(counts.max(initial=0)), "test": classification(
                test, lambda pair: bool(representatives[offsets[pair[0]]] == representatives[offsets[pair[1]]])
            ) if test else None}


def candidate_label_scores(ids, codes, scores, labels):
    offsets = {int(identifier): index for index, identifier in enumerate(ids)}
    result = {}
    for label in labels:
        left, right = sorted(offsets[identifier] for identifier in label.pair)
        code = left * len(ids) + right
        position = np.searchsorted(codes, code)
        if position < len(codes) and codes[position] == code:
            result[label.pair] = float(scores[position])
    return result


def cluster_questions(ids, candidates, features, labels, calibrate, threshold=None, max_extra_pairs=None):
    score_pairs = prepare_pair_scorer(features)
    codes, left, right = unique_edges(candidates)
    scores = np.empty(len(left), dtype=np.float32)
    for first in range(0, len(left), 16_000):
        block = slice(first, first + 16_000)
        scores[block] = score_pairs(left[block], right[block])

    labelled_scores = candidate_label_scores(ids, codes, scores, labels)
    calibration = calibrate(labels, labelled_scores) if labels else None
    threshold_source = "development" if threshold is None else "explicit"
    if threshold is None:
        threshold = calibration["threshold"] if calibration else None
    if threshold is None:
        raise ValueError("No development threshold satisfies the precision requirement. Supply --cluster-threshold.")

    eligible = scores.astype(np.float64) >= threshold
    graph = csr_matrix((np.ones(int(eligible.sum()), dtype=np.int8), (left[eligible], right[eligible])),
                       shape=(len(ids), len(ids)))
    connected = connected_components(graph, directed=False, return_labels=True)[1]
    representatives, stats = complete_link(len(ids), left, right, scores, score_pairs, threshold,
                                           max_extra_pairs=max_extra_pairs)
    test = [label for label in labels if label.split == "test"]
    return representatives, connected, {
        "threshold": threshold,
        "threshold_source": threshold_source,
        "scorer_backend": "numba",
        "direct_pairs": classification(test, lambda pair: labelled_scores.get(pair, -np.inf) >= threshold) if test else None,
        "complete_link": {**cluster_metrics(ids, representatives, labels), **stats},
        "connected_components": cluster_metrics(ids, connected, labels),
    }
