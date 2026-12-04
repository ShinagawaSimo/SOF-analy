"""Compare the historical dense BM25 with the current build."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from evaluation.experiments.retrieval.scale import best_neighbors
from so_dedup.retrieval.index import bm25_matrices, text_matrices
from so_dedup.pipeline.search import measure, ranking_metrics, read_questions
from so_dedup.retrieval.pruning import pruned_top_k
from so_dedup.metrics import classification, load_labels, write_json


def run(args):
    output = args.output
    build = json.loads((output / "build.json").read_text(encoding="utf-8"))
    if build.get("method") != "bm25":
        raise ValueError("Run bm25-build with the current code for this comparison.")
    table_root = output / build["table_root"]
    with np.load(table_root / "bm25-candidates.npz") as saved:
        ids, candidates, reranked, scores = (saved[key] for key in ("ids", "candidates", "ranks", "scores"))
        clusters = {name: saved[name] for name in ("complete_link", "connected_components") if name in saved.files}
    questions = read_questions(args.questions, args.sample_ids)
    if not np.array_equal(ids, [question["question_id"] for question in questions]):
        raise ValueError("The question IDs must match the BM25 build.")
    labels = load_labels(args.labels)
    test = [label for label in labels if label.split == "test"]

    start = perf_counter()
    queries, postings = bm25_matrices(*text_matrices(questions))
    indexed = perf_counter()
    original = best_neighbors(len(ids), lambda left, right: (queries[left:right] @ postings).toarray())
    retrieved = perf_counter()
    pruned, statistics = pruned_top_k(queries, postings, original.shape[1], return_stats=True)
    pruned_done = perf_counter()
    if not np.array_equal(original, pruned) or not np.array_equal(pruned, candidates):
        raise RuntimeError("Block-pruned BM25 differs from the original dense rankings or the saved build.")

    comparisons = {
        "original_bm25": original, "reranked_bm25": reranked,
    }
    report = {
        "questions": len(ids), "manifest_sha256": build["manifest_sha256"],
        "original_seconds": {"index": indexed - start, "retrieve_dense": retrieved - indexed},
        "pruned_comparison": {"seconds": pruned_done - retrieved, **statistics},
        "matching_candidate_slots": int(original.size),
        "new_seconds": build["seconds"],
        "retrieval": {name: ranking_metrics(ids, ranking, test) for name, ranking in comparisons.items()},
        "evaluation": measure(ids, candidates, reranked, scores, labels),
    }
    if "clustering" in build:
        report["clustering"] = build["clustering"]
    if args.postlinks:
        from evaluation.experiments.clustering.scale import community_pairs

        links = pq.ParquetFile(args.postlinks).read_row_groups([0, 3, 6], columns=["PostId", "RelatedPostId", "LinkTypeId"])
        _, external, _ = community_pairs(links, args.questions, ids.tolist(), labels)
        report["community_retrieval"] = {name: ranking_metrics(ids, ranking, external)
                                         for name, ranking in comparisons.items()}
        if clusters:
            offsets = {int(identifier): offset for offset, identifier in enumerate(ids)}
            report["community_clustering"] = {name: classification(external, lambda pair: bool(
                assignments[offsets[pair[0]]] == assignments[offsets[pair[1]]]
            ))["recall"] for name, assignments in clusters.items()}
    write_json(output / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--sample-ids", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--postlinks", type=Path, help="Optional original public PostLinks Parquet")
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
