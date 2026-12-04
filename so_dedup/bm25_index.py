"""BM25 retrieval over sparse inverted postings."""

import re

import numpy as np

from .bm25_pruning import pruned_top_k
from .text import TECHNICAL_STOPWORD_EXCEPTIONS, body_text, technical_tokens


_LEGACY_NOTICE = re.compile(
    r"<blockquote\b[^>]*>\s*(?:<(?:p|strong|b)\b[^>]*>\s*)*"
    r"(?:(?:possible|potential)\s+)?duplicate(?:\s+of)?\s*:[\s\S]*?</blockquote>", re.I,
)


def visible_body(html):
    return body_text(_LEGACY_NOTICE.sub("", html or ""))


def text_matrices(questions):
    """Create the original experiment's title and body token matrices."""
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

    titles = [row["title"] or "" for row in questions]
    bodies = [visible_body(row["body_html"])[:1800] for row in questions]
    stop = sorted(ENGLISH_STOP_WORDS - TECHNICAL_STOPWORD_EXCEPTIONS)
    vectorizer = CountVectorizer(tokenizer=technical_tokens, token_pattern=None, lowercase=False,
                                 stop_words=stop, dtype=np.float32, min_df=2)
    vectorizer.fit(titles + bodies)
    return vectorizer.transform(titles), vectorizer.transform(bodies)


def bm25_matrices(title, body):
    """Build queries and postings with the original experiment's BM25 settings."""
    from scipy.sparse import csr_matrix

    weighted = (title * 2.5 + body).tocsr()
    docs = weighted.shape[0]
    seen = np.asarray((weighted > 0).sum(axis=0)).ravel()
    idf = np.log1p((docs - seen + 0.5) / (seen + 0.5)).astype(np.float32)
    lengths = np.asarray(weighted.sum(axis=1)).ravel()
    norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
    norm = np.repeat(norm, np.diff(weighted.indptr))
    weighted.data = (weighted.data * 2.2 / (weighted.data + norm)) * idf[weighted.indices]

    rows, cols, weights = [], [], []
    for i in range(docs):
        title_terms = set(title.indices[title.indptr[i]:title.indptr[i + 1]])
        body_terms = set(body.indices[body.indptr[i]:body.indptr[i + 1]]) - title_terms
        body_terms = sorted(body_terms, key=lambda term: (-idf[term], term))[:12]
        terms = list(sorted(title_terms)) + body_terms
        rows.extend([i] * len(terms))
        cols.extend(terms)
        weights.extend([1.0] * len(title_terms) + [0.25] * len(body_terms))
    query = csr_matrix((np.asarray(weights, dtype=np.float32), (rows, cols)), shape=weighted.shape)
    return query, weighted.T.tocsr()


class OriginalBM25:
    """The experiment's original scoring with exact block-pruned retrieval."""

    def __init__(self, questions):
        from scipy.sparse import csr_matrix

        questions = list(questions)
        try:
            self.queries, self.postings = bm25_matrices(*text_matrices(questions))
        except ValueError as error:
            if not any(message in str(error) for message in ("empty vocabulary", "no terms remain")):
                raise
            self.queries = csr_matrix((len(questions), 0), dtype=np.float32)
            self.postings = csr_matrix((0, len(questions)), dtype=np.float32)

    def search_all(self, limit=100, *, return_stats=False):
        return pruned_top_k(self.queries, self.postings, limit, return_stats=return_stats)
