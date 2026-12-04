"""Verify matching local and cluster runs, then compare their held-out metrics."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from so_dedup.pipeline.results import evaluate, rows
from so_dedup.metrics import load_labels, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model_node", help="Model review execution location to record")
parser.add_argument("--output", type=Path, default=Path("outputs/cluster-migration"))
parser.add_argument("--local-build", type=Path, default=Path("outputs/scoring-experiment/local"))
args = parser.parse_args()
out = args.output
before = args.local_build
after = out / "lexical"
report = out / "model/metrics.json"
labels = load_labels("evaluation/pilot_labels.csv")
sample_ids = Path("evaluation/sample-ids.txt")

def metadata(root):
    return json.loads((root / "build.json").read_text(encoding="utf-8"))

def index(root, table, key, column=None):
    result = {}
    for row in rows(root, table):
        keyval = tuple(row[field] for field in key)
        assert keyval not in result
        result[keyval] = row[column] if column else tuple(row.items())
    return result

def compare_tables(table, key, column=None):
    a, b = [index(root, table, key, column) for root in (before, after)]
    return {
        "local_rows": len(a), "cluster_rows": len(b),
        "missing_from_cluster": len(a.keys() - b.keys()), "new_on_cluster": len(b.keys() - a.keys()),
        "changed_common": sum(a[k] != b[k] for k in a.keys() & b.keys()),
    }

def scalar_delta():
    def load(root):
        table = pq.read_table(root / "candidates", columns=["left_id", "right_id", "score"])
        left, right, score = [table[field].to_numpy() for field in ("left_id", "right_id", "score")]
        idx = np.lexsort((right, left))
        return left[idx], right[idx], score[idx]

    left_a, right_a, scores_a = load(before)
    left_b, right_b, scores_b = load(after)
    if np.array_equal(left_a, left_b) and np.array_equal(right_a, right_b):
        deltas = np.abs(scores_a - scores_b)
        return {
            "same_keys": True, "equal_scores_including_null": bool(np.array_equal(scores_a, scores_b, equal_nan=True)),
            "max_score_delta": float(np.nanmax(deltas)) if np.isfinite(deltas).any() else None,
        }
    candidate_a = {(l, r) for l, r in zip(left_a, right_a)}
    candidate_b = {(l, r) for l, r in zip(left_b, right_b)}
    return {"same_keys": False, "only_local": len(candidate_a - candidate_b), "only_cluster": len(candidate_b - candidate_a)}

def compact(metrics, model=None):
    return {
        "candidate_recall": metrics["known_positive_candidate_recall"],
        "title_baseline_recall_at_10": metrics["baseline_title_recall_at_10"],
        "recall_at_10": metrics["three_field_recall_at_10"],
        "pair_classifier": metrics["pair_classification"] if model is None else model["reviewed_pair_decisions"],
        "clusters": metrics["cluster_classification"] if model is None else model["guarded"],
    }

hydra = metadata(after)
local = metadata(before)
reference_eval = evaluate(before, labels)
new_eval = evaluate(after, labels)
pair_eval = json.loads(report.read_text(encoding="utf-8"))
known_reference_onnx = json.loads(Path("docs/experiments/pair-model/rescue/metrics.json").read_text(encoding="utf-8"))
identity = compare_tables("questions", ["question_id"], "question_id")
ranking = compare_tables("retrieval", ["question_id", "rank"], "neighbor_id")
clusters = compare_tables("clusters", ["question_id"], "cluster_id")
assert identity["cluster_rows"] == 5000 and identity["missing_from_cluster"] == identity["new_on_cluster"] == 0
assert clusters["cluster_rows"] == 5000
evidence = json.loads((out / "spark-events.json").read_text(encoding="utf-8"))
assert evidence["application_id"] == hydra["application_id"]
assert len(evidence["successful_tasks_per_host"]) >= 2
assert pair_eval["questions"] == 5000 and pair_eval["preserves_existing_multi_member_clusters"]
guarded_rows = pq.read_table(out / "model/guarded-clusters").to_pylist()
lexical_assignments = {row["question_id"]: row["cluster_id"] for row in rows(after, "clusters")}
guarded_assignments = {row["question_id"]: row["cluster_id"] for row in guarded_rows}
assert len(guarded_rows) == len(guarded_assignments) == 5000
assert lexical_assignments.keys() == guarded_assignments.keys()
before_sizes = Counter(lexical_assignments.values())
after_sizes = Counter(guarded_assignments.values())
protected = sum(before_sizes[rep] > 1 for rep in lexical_assignments.values())
assert all(guarded_assignments[q] == rep for q, rep in lexical_assignments.items() if before_sizes[rep] > 1)
assert all(row["cluster_size"] == after_sizes[row["cluster_id"]] for row in guarded_rows)
assert {int(line) for line in sample_ids.read_text().splitlines()} == lexical_assignments.keys()
export_seconds = json.loads((out / "model/export.json").read_text(encoding="utf-8"))["seconds"]
guarded_hash = (out / "model/hdfs-guarded.sha256").read_text(encoding="utf-8").strip()
assert guarded_hash == sha256((out / "model/guarded-clusters/part-00000.parquet").read_bytes()).hexdigest()
pair = pair_eval["cluster_results"]["test"]
assert pair["baseline"] == new_eval["cluster_classification"]
payload = {
    "evaluation_sample": {
        "test_pairs": new_eval["test_pairs"], "test_positives": new_eval["test_positives"],
        "sample_ids_sha256": sha256(sample_ids.read_bytes()).hexdigest(),
        "labels_sha256": sha256(Path("evaluation/pilot_labels.csv").read_bytes()).hexdigest(),
    },
    "migration": {"question_ids": identity, "candidate_pairs": scalar_delta(), "top10_rank": ranking, "cluster_assignments": clusters,
        "model_cluster_validation": {"questions": len(guarded_rows), "protected_existing_multi_member_assignments": protected,
            "clusters_total": len(after_sizes), "largest_cluster": max(after_sizes.values()),
            "multi_member_clusters": sum(size > 1 for size in after_sizes.values())},
    },
    "local_reference": compact(reference_eval),
    "local_reference_with_guarded_model": known_reference_onnx["cluster_results"]["test"]["singleton_rescue"],
    "cluster_lexical": compact(new_eval),
    "cluster_with_model": compact(new_eval, pair),
    "execution": {
        "local_reference": local, "cluster": hydra, "spark_events": evidence,
        "model": pair_eval, "model_location": args.model_node,
        "model_input_export_seconds": export_seconds,
        "measured_pipeline_stage_seconds": round(hydra["seconds"] + export_seconds + pair_eval["seconds"], 2),
        "guarded_hdfs_path": f"{hydra['table_root'].rsplit('/', 1)[0]}/guarded-clusters",
        "guarded_hdfs_sha256": guarded_hash,
    }
}
write_json(out / "comparison.json", payload)
