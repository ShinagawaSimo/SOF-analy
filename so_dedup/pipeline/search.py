"""Build and evaluate the local BM25 retrieval pipeline."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..retrieval.index import OriginalBM25
from ..retrieval.ranking import RankingFeatures, rerank
from ..metrics import classification, recall_at_k, write_json


FIELDS = ("question_id", "title", "body_html", "tags", "link")
LIMIT = 100
PAIR_PRECISION_TARGET = 0.85


def read_questions(source, manifest=None):
    parquet = pq.ParquetFile(source)
    if manifest is None:
        table = parquet.read(columns=FIELDS)
    else:
        identifiers = [int(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
        if not identifiers or min(identifiers) < 1 or len(set(identifiers)) != len(identifiers):
            raise ValueError("Sample IDs must be distinct positive integers.")
        wanted = pa.array(identifiers, type=parquet.schema_arrow.field("question_id").type)
        parts = [batch.filter(pc.is_in(batch.column(0), value_set=wanted))
                 for batch in parquet.iter_batches(batch_size=8192, columns=FIELDS)]
        table = pa.Table.from_batches(parts)
        if sorted(table["question_id"].to_pylist()) != sorted(identifiers):
            raise ValueError("The question table must contain each requested ID exactly once.")
    table = table.filter(pc.greater(table["question_id"], 0)).sort_by("question_id")
    ids = table["question_id"].to_numpy()
    if not ids.size or np.any(ids[1:] == ids[:-1]):
        raise ValueError("The question table must contain unique positive IDs.")
    return table.to_pylist()


def ranking_metrics(ids, ranking, labels):
    offsets = {identifier: position for position, identifier in enumerate(ids.tolist())}
    positives = [label for label in labels if label.duplicate]
    known = {identifier for label in positives for identifier in label.pair}
    neighbors = {identifier: ids[ranking[offsets[identifier]][ranking[offsets[identifier]] >= 0]].tolist()
                 for identifier in known}
    found = sum(b in neighbors[a] or a in neighbors[b] for a, b in (label.pair for label in positives))
    return {"positives": len(positives), "candidates_found": found,
            "candidate_recall": found / len(positives) if positives else None,
            "recall_at_10": recall_at_k(labels, neighbors),
            "directed_candidates": int(np.count_nonzero(ranking >= 0))}


def labelled_scores(ids, ranks, scores, labels):
    offsets = {identifier: position for position, identifier in enumerate(ids.tolist())}
    results = {}
    for label in labels:
        left, right = (offsets[identifier] for identifier in label.pair)
        forward = scores[left, ranks[left] == right]
        backward = scores[right, ranks[right] == left]
        if len(forward) or len(backward):
            results[label.pair] = float(max(forward.max(initial=-np.inf), backward.max(initial=-np.inf)))
    return results


def pair_metrics(labels, scores):
    development = [label for label in labels if label.split == "dev"]
    test = [label for label in labels if label.split == "test"]
    thresholds = {scores[label.pair] for label in development if label.pair in scores}
    feasible = []
    for threshold in thresholds:
        metrics = classification(development, lambda pair: scores.get(pair, -np.inf) >= threshold)
        if metrics["precision"] is not None and metrics["precision"] >= PAIR_PRECISION_TARGET:
            feasible.append((metrics["recall"] or 0, metrics["precision"], threshold, metrics))
    if not feasible:
        return {"threshold": None, "development": None, "test": None}
    _, _, threshold, development_result = max(feasible, key=lambda option: option[:3])
    return {"threshold": threshold, "development": development_result,
            "test": classification(test, lambda pair: scores.get(pair, -np.inf) >= threshold)}


def measure(ids, candidates, ranks, scores, labels):
    known_ids = {identifier for label in labels for identifier in label.pair}
    missing = known_ids.difference(ids.tolist())
    if missing:
        raise ValueError(f"Label question IDs absent from the build: {sorted(missing)[:10]}")
    test = [label for label in labels if label.split == "test"]
    return {
        "original_bm25": ranking_metrics(ids, candidates, test),
        "reranked_bm25": ranking_metrics(ids, ranks, test),
        "direct_pairs": pair_metrics(labels, labelled_scores(ids, ranks, scores, labels)),
    }


def build(source, manifest, output, labels, *, complete_link=False, cluster_threshold=None, cluster_budget=None):
    if cluster_threshold is not None and (not np.isfinite(cluster_threshold) or not 0 < cluster_threshold <= 1):
        raise ValueError("--cluster-threshold must be in (0, 1].")
    start = perf_counter()
    questions = read_questions(source, manifest)
    ids = np.asarray([row["question_id"] for row in questions], dtype=np.int64)
    loaded = perf_counter()
    index = OriginalBM25(questions)
    indexed = perf_counter()
    candidates, pruning = index.search_all(limit=LIMIT, return_stats=True)
    retrieved = perf_counter()
    features = RankingFeatures(questions)
    ranks, scores = rerank(questions, candidates, limit=LIMIT, features=features)
    ranked = perf_counter()
    metrics = measure(ids, candidates, ranks, scores, labels) if labels else None

    assignments = {}
    seconds = {"load": loaded - start, "index": indexed - loaded, "retrieve": retrieved - indexed,
               "rerank": ranked - retrieved}
    representatives = connected = clustering = None
    if complete_link:
        from ..clustering.partition import cluster_questions

        cluster_started = perf_counter()
        representatives, connected, clustering = cluster_questions(ids, candidates, features, labels, pair_metrics,
                                                                  threshold=cluster_threshold,
                                                                  max_extra_pairs=cluster_budget)
        seconds["clustering"] = perf_counter() - cluster_started

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "method": "bm25", "status": "trial" if clustering else "retrieval_only", "questions": len(ids),
        "manifest_sha256": sha256(Path(manifest).read_bytes()).hexdigest() if manifest else None,
        "seconds": seconds,
        "evaluation": metrics,
        "pruning": pruning,
    }
    if clustering is not None:
        metadata["clustering"] = clustering
        assignments.update(complete_link=representatives, connected_components=connected)
    table_root = Path(mkdtemp(prefix="run-", dir=output))
    save_tables(table_root, questions, ids, ranks, scores)
    if representatives is not None:
        sizes = np.bincount(representatives, minlength=len(ids))
        pq.write_table(pa.table({"question_id": ids, "cluster_id": ids[representatives],
                                 "representative_id": ids[representatives], "cluster_size": sizes[representatives]}),
                       table_root / "clusters")
    np.savez(table_root / "bm25-candidates.npz", ids=ids, candidates=candidates, ranks=ranks, scores=scores, **assignments)
    metadata["table_root"] = table_root.name
    metadata["seconds"]["total"] = perf_counter() - start
    staged_metadata = output / f"build-{uuid4().hex}.json"
    write_json(staged_metadata, metadata)
    staged_metadata.replace(output / "build.json")
    return metadata


def save_tables(directory, questions, ids, ranks, scores):
    question_rows = [{"question_id": row["question_id"], "title": row["title"] or "",
                      "body_html": row["body_html"],
                      "tags": row["tags"] or [], "link": row["link"]} for row in questions]
    pq.write_table(pa.Table.from_pylist(question_rows), directory / "questions")
    save_retrieval(directory / "retrieval", ids, ranks, scores)


def save_retrieval(path, ids, ranks, scores):
    top_ranks = ranks[:, :10]
    rows, cols = np.nonzero(top_ranks >= 0)
    pq.write_table(pa.table({"question_id": ids[rows], "neighbor_id": ids[top_ranks[rows, cols]],
                             "rank": (cols + 1).astype(np.int32), "score": scores[rows, cols]}), path)


def evaluate(output, labels):
    output = Path(output)
    data = json.loads((output / "build.json").read_text(encoding="utf-8"))
    table_root = output / data["table_root"]
    with np.load(table_root / "bm25-candidates.npz") as saved:
        ids, candidates = saved["ids"], saved["candidates"]
        metrics = measure(ids, candidates, saved["ranks"], saved["scores"], labels)
        if "complete_link" in saved.files:
            from ..clustering.partition import cluster_metrics

            for method in ("complete_link", "connected_components"):
                metrics[method] = cluster_metrics(ids, saved[method], labels)
    result = {"evaluation": metrics, "seconds": data["seconds"]}
    write_json(output / "evaluation.json", result)
    return result
