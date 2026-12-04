"""Rerank BM25 candidates using corpus and candidate-set text statistics."""

import re

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import MultiLabelBinarizer

from .bm25_index import visible_body
from .text import tokens


SENTENCE_BREAK = re.compile(r"\n+|(?<=[.?!])\s+")
FEATURE_WEIGHTS = (0.50, 0.16, 0.05, 0.17, 0.12)


def evidence_terms(value):
    words = tokens(value)
    return words + [f"{left} {right}" for left, right in zip(words, words[1:])]


def term_matrix(texts, analyzer, *, minimum_documents=1, binary=False):
    vectorizer = CountVectorizer(analyzer=analyzer, dtype=np.float32, min_df=minimum_documents, binary=binary)
    try:
        return vectorizer.fit_transform(texts)
    except ValueError as error:
        if "empty vocabulary" not in str(error) and "no terms remain" not in str(error).lower():
            raise
        return csr_matrix((len(texts), 0), dtype=np.float32)


def tfidf(texts):
    counts = term_matrix(texts, tokens)
    return TfidfTransformer().fit_transform(counts) if counts.shape[1] else counts


def pair_similarity(matrix, left, right):
    return np.asarray(matrix[left].multiply(matrix[right]).sum(axis=1)).ravel()


def weighted_tags(questions):
    labels = [tuple(tag.strip().casefold() for tag in row.get("tags") or () if tag and tag.strip())
              for row in questions]
    matrix = MultiLabelBinarizer(sparse_output=True).fit_transform(labels).astype(np.float32).tocsr()
    frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
    idf = np.log((matrix.shape[0] + 1) / (frequency + 1)).astype(np.float32)
    matrix.data = idf[matrix.indices]
    weights = np.asarray(matrix.sum(axis=1)).ravel()
    # The sparse dot product sums IDF over tags shared by each pair.
    matrix.data = np.sqrt(matrix.data)
    return matrix, weights


def local_similarity(matrix, left, right, row_numbers, candidate_counts):
    """Downweight terms shared by many of this query's BM25 candidates."""
    if not matrix.shape[1]:
        return np.zeros(len(left), dtype=np.float32)
    intersection = matrix[left].multiply(matrix[right]).tocsr()
    owner = np.repeat(row_numbers, np.diff(intersection.indptr))
    keys = owner.astype(np.int64) * matrix.shape[1] + intersection.indices
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    weights = np.log((candidate_counts[owner] + 1) / (counts[inverse] + 1))
    intersection.data = weights.astype(np.float32)
    matches = np.asarray(intersection.sum(axis=1)).ravel()
    lengths = np.diff(matrix.indptr)
    denominator = np.maximum(1, np.sqrt(lengths[left].astype(np.float32) * lengths[right]))
    # The scale keeps the local bonus small beside the global TF-IDF signals.
    return (matches / (2 * denominator)).clip(0, 1)


class RankingFeatures:
    """Shared sparse representations for directed ranking and symmetric pair scoring."""

    def __init__(self, questions):
        titles = [question.get("title") or "" for question in questions]
        bodies = [visible_body(question.get("body_html")) if question.get("body_html") else question.get("body") or ""
                  for question in questions]
        self.title = tfidf(titles)
        self.body = tfidf(bodies)
        self.focus = term_matrix(titles, evidence_terms, minimum_documents=max(1, min(2, len(titles))), binary=True)
        self.tags, self.tag_weights = weighted_tags(questions)

    def for_pairs(self, left, right):
        title_scores = pair_similarity(self.title, left, right)
        body_scores = pair_similarity(self.body, left, right)
        shared = pair_similarity(self.tags, left, right)
        union = self.tag_weights[left] + self.tag_weights[right] - shared
        tag_scores = np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)
        return np.column_stack((title_scores, body_scores, tag_scores))

    def for_queries(self, ranking, query_offsets):
        block = ranking[query_offsets]
        row_numbers, ranks = np.nonzero(block >= 0)
        left = query_offsets[row_numbers]
        right = block[row_numbers, ranks]
        pair_features = self.for_pairs(left, right)
        candidate_counts = np.count_nonzero(block >= 0, axis=1)
        local_scores = local_similarity(self.focus, left, right, row_numbers, candidate_counts)
        rank_prior = 1 / np.log2(ranks.astype(np.float32) + 2)
        return row_numbers, ranks, np.column_stack((pair_features, local_scores, rank_prior))


def rerank(questions, ranking, limit=10, *, features=None):
    """Return document offsets and scores for each query's reranked results."""
    if limit < 1:
        raise ValueError("limit must be positive")
    ranking = np.asarray(ranking)
    if ranking.ndim != 2 or len(ranking) != len(questions):
        raise ValueError("ranking must have one row per question")
    if not np.issubdtype(ranking.dtype, np.integer) or np.any((ranking < -1) | (ranking >= len(questions))):
        raise ValueError("ranking offsets must refer to questions or use -1 for missing results")
    offsets = np.full((len(ranking), limit), -1, dtype=np.int32)
    scores = np.zeros(offsets.shape, dtype=np.float32)
    if not len(ranking) or not ranking.shape[1]:
        return offsets, scores
    features = RankingFeatures(questions) if features is None else features

    for first in range(0, len(ranking), 128):
        block = ranking[first:first + 128]
        query_offsets = np.arange(first, first + len(block))
        row_numbers, ranks, values = features.for_queries(ranking, query_offsets)

        block_scores = np.full(block.shape, -np.inf, dtype=np.float32)
        block_scores[row_numbers, ranks] = sum(
            weight * values[:, column] for column, weight in enumerate(FEATURE_WEIGHTS)
        )
        order = np.argsort(-block_scores, axis=1, kind="stable")[:, :limit]
        results = np.take_along_axis(block, order, axis=1)
        result_scores = np.take_along_axis(block_scores, order, axis=1)
        stop = first + len(block)
        offsets[first:stop, :order.shape[1]] = results
        scores[first:stop, :order.shape[1]] = np.where(results >= 0, result_scores, 0)
    return offsets, scores


def matched_snippet(query, candidate, max_chars=240):
    """Return a visible source sentence describing the match for one candidate."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    query_body = visible_body(query.get("body_html")) if query.get("body_html") else query.get("body") or ""
    candidate_body = (visible_body(candidate.get("body_html")) if candidate.get("body_html")
                      else candidate.get("body") or "")
    query_terms = set(evidence_terms(query.get("title") or query_body))
    passages = SENTENCE_BREAK.split(candidate_body)
    sentences = [passage.strip() for passage in passages if passage.strip()]
    if candidate.get("title"):
        sentences.append(candidate["title"])
    matches = max(sentences, key=lambda text: len(query_terms.intersection(evidence_terms(text))), default="")
    return matches if len(matches) <= max_chars else f"{matches[:max_chars - 1].rstrip()}…"
