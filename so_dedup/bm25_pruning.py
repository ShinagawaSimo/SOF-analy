"""Exact BM25 Top-K retrieval using per-term document-block score bounds."""

from operator import index

import numpy as np


def pruned_top_k(queries, postings, limit, *, block_size=128, return_stats=False):
    """Return exact directed rankings for nonnegative float32 BM25 CSR matrices."""
    try:
        from ._bm25_block_kernel import rank_blocks
    except ModuleNotFoundError as error:
        if error.name not in {"numba", "llvmlite"}:
            raise
        raise ValueError("BM25 retrieval requires Numba. Install requirements-bm25.txt.") from error
    limit, block_size = index(limit), index(block_size)
    if limit <= 0 or block_size <= 0:
        raise ValueError("limit and block_size must be positive")
    document_count, term_count = queries.shape
    if postings.shape != (term_count, document_count):
        raise ValueError("The two matrices must represent queries and postings over the same corpus")
    block_size = min(block_size, max(1, document_count))
    if max(document_count, term_count, limit) > np.iinfo(np.int32).max:
        raise ValueError("The corpus, vocabulary and limit must fit in signed 32-bit integers")
    for matrix in (queries, postings):
        if matrix.format != "csr" or matrix.dtype != np.float32:
            raise ValueError("BM25 block pruning requires float32 CSR matrices")
        matrix.check_format(full_check=True)
        if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
            raise ValueError("BM25 block pruning requires finite, nonnegative weights")
    if not postings.has_canonical_format:
        raise ValueError("BM25 postings must be sorted with unique document offsets per term")

    rankings, counts = rank_blocks(queries.indptr, queries.indices, queries.data,
                                   postings.indptr, postings.indices, postings.data, block_size, limit)
    if return_stats:
        names = ("candidate_blocks", "scored_blocks", "candidate_postings", "scored_postings")
        return rankings, dict(zip(names, map(int, counts), strict=True))
    return rankings
