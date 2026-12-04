import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from so_dedup.pipeline.results import rows
from so_dedup.metrics import classification, load_labels, recall_at_k, write_json
from so_dedup.similarity.profiles import PROFILES
from so_dedup.pipeline.spark import (
    cluster_questions, combined_score, pair_signals, questions, spark_session, vectorize,
)

old = Path("outputs/sql-cleaning/local").resolve()
out = Path("outputs/scoring-experiment").resolve()
out.mkdir(parents=True, exist_ok=True)
scratch = out
score_path = scratch / "scores"
outside = (17870, 33797608)
true_case = (1655599, 9526550)
profiles = list(PROFILES)
grid = [tick / 100 for tick in range(70, 14, -1)]
labels = load_labels("evaluation/pilot_labels.csv")
development = [label for label in labels if label.split == "dev"]
test = [label for label in labels if label.split == "test"]
indexed = sorted(row["question_id"] for row in rows(old, "questions", ["question_id"]))
labels_ids = sorted({question for label in labels for question in label.pair})
index = {value: pos for pos, value in enumerate(indexed)}
size = len(indexed)

def encode(left, right):
    return min(left, right) * size + max(left, right)

def collect_scores(path, names):
    table = pq.read_table(path)
    left = np.searchsorted(indexed, table["left_id"].to_numpy())
    right = np.searchsorted(indexed, table["right_id"].to_numpy())
    keys = left * size + right
    ordering = np.argsort(keys)
    assert len(np.unique(keys)) == len(keys)
    return keys[ordering], {name: table[name].to_numpy()[ordering] for name in names}

def write_scores(candidates, features, path):
    pair_signals(candidates, features).checkpoint(eager=True).select(
        "left_id", "right_id", *[combined_score(name).alias(name) for name in profiles],
    ).write.mode("overwrite").parquet(str(path))

def representatives(edge_keys, edge_scores, priority):
    """Replay descending thresholds with union-find and the Spark representative ordering."""
    edge_indices = np.flatnonzero(edge_scores >= min(grid))
    order = edge_indices[np.argsort(-edge_scores[edge_indices], kind="stable")]
    edges = [(int(edge_keys[pos] // size), int(edge_keys[pos] % size), edge_scores[pos]) for pos in order]
    parent = list(range(size))
    counts = [1] * size
    reps = list(range(size))
    results = {}
    def find(vertex):
        while vertex != parent[vertex]:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex
    cursor = 0
    for threshold in grid:
        while cursor < len(edges) and edges[cursor][2] >= threshold:
            left, right, _ = edges[cursor]
            cursor += 1
            a, b = find(left), find(right)
            if a == b:
                continue
            if counts[a] < counts[b]:
                a, b = b, a
            parent[b] = a
            counts[a] += counts[b]
            if priority[reps[b]] < priority[reps[a]]:
                reps[a] = reps[b]
        results[threshold] = np.array([reps[find(vertex)] for vertex in range(size)])
    return results

def get_membership(representatives, threshold, score_keys, score_values):
    each = np.arange(size)
    codes = np.minimum(each, representatives) * size + np.maximum(each, representatives)
    verdicts = np.zeros(size, dtype=bool)
    different = each != representatives
    needed = codes[different]
    found = np.searchsorted(score_keys, needed)
    assert np.array_equal(score_keys[found], needed)
    verdicts[different] = score_values[found] >= threshold
    return np.where(verdicts, representatives, each)

def same_cluster(membership, pair):
    return bool(membership[index[pair[0]]] == membership[index[pair[1]]])

def top_ten(candidate_keys, scores):
    table = pq.read_table(old / "directed_candidates", columns=["question_id", "neighbor_id"])
    left = np.searchsorted(indexed, table["question_id"].to_numpy())
    right = np.searchsorted(indexed, table["neighbor_id"].to_numpy())
    keys = np.minimum(left, right) * size + np.maximum(left, right)
    indices = np.searchsorted(candidate_keys, keys)
    assert np.array_equal(candidate_keys[indices], keys)
    directed = scores[indices]
    known = set(labels_ids)
    results = {}
    for pos in np.lexsort((right, -directed, left)):
        query = indexed[left[pos]]
        if query in known and np.isfinite(directed[pos]):
            query_results = results.setdefault(query, [])
            if len(query_results) < 10:
                query_results.append(indexed[right[pos]])
    return recall_at_k(test, results)

spark = spark_session("local[4]")
spark.sparkContext.setLogLevel("ERROR")
checkpoint = str(out / "checkpoints")
spark.sparkContext.setCheckpointDir(checkpoint)
try:
    sample = questions(spark, "so_questions_mysql.parquet", len(indexed), labels_ids).checkpoint(eager=True)
    ranked = sorted(sample.select("question_id", "accepted_answer_id", "score").collect(), key=lambda row: (
        row.accepted_answer_id is None, row.score is None, -(row.score or 0), row.question_id,
    ))
    assert sorted(row.question_id for row in ranked) == indexed
    priority = {index[row.question_id]: rank for rank, row in enumerate(ranked)}
    features = vectorize(sample).checkpoint(eager=True).persist()
    keys = spark.read.parquet(str(old / "candidates")).select("left_id", "right_id")
    write_scores(keys, features, score_path)
    print("All four formulas scored on the fixed candidate pool.", flush=True)
    candidate_keys, main_scores = collect_scores(score_path, profiles)
    baseline_keys, baseline_scores = collect_scores(old / "candidates", ["score"])
    assert np.array_equal(baseline_keys, candidate_keys)
    assert np.allclose(main_scores["baseline"], baseline_scores["score"], atol=0, rtol=0, equal_nan=True)
    assignments = {name: representatives(candidate_keys, main_scores[name], priority) for name in profiles}
    needed = set()
    for threshold_plans in assignments.values():
        for reps in threshold_plans.values():
            each = np.arange(size)
            different = each != reps
            needed.update((np.minimum(each, reps) * size + np.maximum(each, reps))[different].tolist())
    for pair in (outside, true_case):
        needed.add(encode(index[pair[0]], index[pair[1]]))
    missing = sorted(needed.difference(candidate_keys.tolist()))
    rep_scores_path = scratch / "representative_scores"
    rep_pairs = spark.createDataFrame(
        [(indexed[code // size], indexed[code % size]) for code in missing], "left_id long, right_id long"
    )
    write_scores(rep_pairs, features, rep_scores_path)
    rep_keys, rep_scores = collect_scores(rep_scores_path, profiles)
    all_keys = np.concatenate((candidate_keys, rep_keys))
    order = np.argsort(all_keys)
    all_keys = all_keys[order]
    thresholds = {}
    all_memberships = {}
    chosen_per_profile = {}
    audits = {}
    for name in profiles:
        all_scores = np.concatenate((main_scores[name], rep_scores[name]))[order]
        audits[name] = {f"{a}-{b}": float(all_scores[np.searchsorted(all_keys, encode(index[a], index[b]))])
                        for a, b in (outside, true_case)}
        thresholds[name] = []
        all_memberships[name] = {}
        for threshold, reps in assignments[name].items():
            membership = get_membership(reps, threshold, all_keys, all_scores)
            all_memberships[name][threshold] = membership
            def predicts(pair):
                return same_cluster(membership, pair)
            thresholds[name].append({
                "scorer": name, "threshold": threshold,
                "dev_clusters": classification(development, predicts),
                "holdout_clusters": classification(test, predicts),
                "multi_member_clusters": sum(count > 1 for count in Counter(membership).values()),
                "known_false_merge": predicts(outside),
                "known_true_merge": predicts(true_case),
            })
        eligible = [r for r in thresholds[name] if (r["dev_clusters"]["precision"] or 0) >= 0.85]
        def rank(row):
            metrics = row["dev_clusters"]
            return metrics["recall"], metrics["precision"], row["threshold"]
        if eligible:
            chosen_per_profile[name] = max(eligible, key=rank)
            print(name, json.dumps(chosen_per_profile[name]), flush=True)
    baseline = next(item for item in thresholds["baseline"] if item["threshold"] == .35)
    baseline_members = all_memberships["baseline"][.35]
    original_members = rows(old, "clusters", ["question_id", "cluster_id"])
    assert all(indexed[baseline_members[index[r["question_id"]]]] == r["cluster_id"] for r in original_members)
    winner = max(chosen_per_profile.values(), key=lambda row: (
        row["dev_clusters"]["recall"], row["dev_clusters"]["precision"], row["scorer"] == "baseline", row["threshold"]
    ))
    experimental = winner["holdout_clusters"]
    reference = baseline["holdout_clusters"]
    promote = (
        (experimental["precision"] or 0) >= 0.85
        and experimental["recall"] > reference["recall"]
        and experimental["f1"] > reference["f1"]
        and not winner["known_false_merge"]
    )
    selected = winner if promote else baseline
    scorer = selected["scorer"]
    ranked_score = spark.read.parquet(str(score_path)).select("left_id", "right_id", f"`{scorer}`").withColumnRenamed(scorer, "score")
    graphframes = cluster_questions(features, ranked_score, selected["threshold"], checkpoint, scorer).checkpoint(eager=True)
    graph = {row.question_id: row.cluster_id for row in graphframes.select("question_id", "cluster_id").collect()}
    equivalent = all(indexed[all_memberships[scorer][selected["threshold"]][index[q]]] == c for q, c in graph.items())
    assert equivalent and len(graph) == size
    graphframes.write.mode("overwrite").parquet(str(out / "selected-clusters"))
    report = {
        "questions": size, "candidate_pairs": len(candidate_keys), "extra_representative_pairs": len(missing),
        "profile_options": {name: {"weights": list(info.weights), "tag_feature": info.tag_feature}
                            for name, info in PROFILES.items()},
        "thresholds": grid, "baseline": baseline, "dev_winner": winner, "recommended": selected,
        "promotion_rule": "Held-out recall and F1 must improve versus baseline, precision >= 0.85, audited false merge absent.",
        "profile_dev_optima": chosen_per_profile, "all_comparisons": thresholds,
        "recall_at_10": {name: top_ten(candidate_keys, score) for name, score in main_scores.items()},
        "audit_pair_scores": audits,
        "baseline_graph_matches_previous": True, "selected_graph_verified_in_spark": equivalent,
    }
    write_json(out / "comparison.json", report)
    print("Recommended:", json.dumps(selected), flush=True)
finally:
    spark.stop()
