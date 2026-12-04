"""Evaluate lexical and semantic score fusion on a saved BM25 candidate graph."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from so_dedup.pipeline.search import PAIR_PRECISION_TARGET, pair_metrics
from so_dedup.clustering.partition import candidate_label_scores
from so_dedup.similarity.fusion import FusionScorer, blend_scores, normalize_lexical
from so_dedup.similarity.weight_fit import fit_lexical_weight
from so_dedup.retrieval.ranking import RankingFeatures
from so_dedup.clustering.complete_link import complete_link, unique_edges
from so_dedup.metrics import Label, classification, load_labels, write_json


FIXED_WEIGHTS = (1.0, 0.75, 0.50, 0.25, 0.0)


def evaluate_weight(ids, edges, scores, score_pairs, labels, community, budget):
    """Calibrate direct scores on development labels and evaluate the resulting partition."""
    codes, left, right = edges
    calibration = pair_metrics(labels, candidate_label_scores(ids, codes, scores, labels))
    threshold = calibration["threshold"]
    report = {"threshold": threshold, "direct_pairs": calibration, "extra_pair_budget": budget}
    if threshold is None:
        return {**report, "status": "no_development_threshold"}

    start = perf_counter()
    groups, counts = complete_link(len(ids), left, right, scores, score_pairs, threshold,
                                  max_extra_pairs=budget)
    locations = {int(identifier): offset for offset, identifier in enumerate(ids)}

    def same_cluster(pair):
        return bool(groups[locations[pair[0]]] == groups[locations[pair[1]]])

    community_metrics = classification(community, same_cluster)
    return {
        **report, **counts, "status": "completed", "seconds": perf_counter() - start,
        "largest_cluster": int(np.unique(groups, return_counts=True)[1].max()),
        "development": classification([label for label in labels if label.split == "dev"], same_cluster),
        "test": classification([label for label in labels if label.split == "test"], same_cluster),
        "community": {"merged": community_metrics["tp"], "positives": len(community),
                      "recall": community_metrics["recall"]},
    }


def choose_mixed_weight(results):
    feasible = [result for result in results if 0 < result["weight"] < 1 and result["status"] == "completed"
                and (result["development"]["precision"] or 0) >= PAIR_PRECISION_TARGET]
    if not feasible:
        return None
    winner = max(feasible, key=lambda result: (result["development"]["recall"],
                                               result["development"]["precision"], result["weight"]))
    return winner["weight"]


def run(build_directory, assets, labels_path, community_path, output, sweep_budget):
    if sweep_budget < 0:
        raise ValueError("The sweep budget must be nonnegative.")
    build = json.loads((build_directory / "build.json").read_text(encoding="utf-8"))
    tables = build_directory / build["table_root"]
    with np.load(tables / "bm25-candidates.npz") as saved:
        ids, candidates = saved["ids"], saved["candidates"]
    if (candidates.ndim != 2 or candidates.shape[0] != len(ids)
            or not np.issubdtype(candidates.dtype, np.integer)
            or np.any((candidates < -1) | (candidates >= len(ids)))
            or np.any(candidates == np.arange(len(ids))[:, None])):
        raise ValueError("The saved candidate graph contains invalid question offsets.")
    questions = pq.read_table(tables / "questions").sort_by("question_id").to_pylist()
    if not np.array_equal(ids, np.load(assets / "ids.npy")) or not np.array_equal(
        ids, [question["question_id"] for question in questions]
    ):
        raise ValueError("Question IDs must match the embeddings, candidate graph, and question rows in the same order.")
    labels = load_labels(labels_path)
    development = [label for label in labels if label.split == "dev"]
    if {label.duplicate for label in development} != {False, True}:
        raise ValueError("Weight fitting requires positive and negative development labels.")
    community = [Label(int(left), int(right), True, "test", "postlinks", "")
                 for left, right in json.loads(community_path.read_text(encoding="utf-8"))]
    locations = {int(identifier): offset for offset, identifier in enumerate(ids)}
    missing = {identifier for label in [*labels, *community] for identifier in label.pair if identifier not in locations}
    if missing:
        raise ValueError(f"Labeled questions absent from the saved build: {sorted(missing)[:10]}")

    features = RankingFeatures(questions)
    fusion = FusionScorer(features, np.load(assets / "embeddings.npy"))
    pairs = np.asarray([[locations[identifier] for identifier in label.pair] for label in development], dtype=np.int64)
    lexical, semantic = fusion.pair_components(pairs[:, 0], pairs[:, 1])
    learned, fit = fit_lexical_weight(np.column_stack((normalize_lexical(lexical), semantic)),
                                     [label.duplicate for label in development])

    edges = unique_edges(candidates)
    _, left, right = edges
    raw_lexical = np.empty(len(left), dtype=np.float32)
    semantic_scores = np.empty_like(raw_lexical)
    for start in range(0, len(left), 32_768):
        block = slice(start, start + 32_768)
        raw_lexical[block], semantic_scores[block] = fusion.pair_components(left[block], right[block])
    lexical_scores = normalize_lexical(raw_lexical)

    def evaluate(weight, budget):
        if weight == 1.0:
            scores, scorer = raw_lexical, fusion.lexical_scorer
        else:
            scores = blend_scores(lexical_scores, semantic_scores, weight)
            scorer = fusion.scorer(weight)
        result = evaluate_weight(ids, edges, scores, scorer, labels, community, budget)
        print(f"w={weight:.6f} budget={budget} {result['status']}", flush=True)
        return {"weight": weight, "score_scale": "original_lexical" if weight == 1 else "normalized_fusion", **result}

    report = {
        "questions": len(ids), "manifest_sha256": build["manifest_sha256"],
        "embedding_provenance": json.loads((assets / "provenance.json").read_text(encoding="utf-8")),
        "fixed_weights": FIXED_WEIGHTS, "fit": fit, "sweep_budget": sweep_budget, "sweep": [], "unlimited": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    for weight in dict.fromkeys((*FIXED_WEIGHTS, learned)):
        report["sweep"].append(evaluate(weight, sweep_budget))
        write_json(output, report)
    selected = choose_mixed_weight([result for result in report["sweep"] if result["weight"] in FIXED_WEIGHTS])
    report["selected_mixed_weight_at_sweep_budget"] = selected
    for weight in dict.fromkeys(weight for weight in (1.0, selected, learned) if weight is not None):
        report["unlimited"].append(evaluate(weight, None))
        write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--community-pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweep-budget", type=int, default=25_000)
    args = parser.parse_args()
    run(args.build, args.assets, args.labels, args.community_pairs, args.output, args.sweep_budget)


if __name__ == "__main__":
    main()
