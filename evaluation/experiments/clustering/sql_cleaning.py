"""Compare the SQL-cleaned prototype with the prior run on the same labelled questions."""
import json
from pathlib import Path

from pyspark.sql import functions as F

from so_dedup.pipeline.results import evaluate, rows
from so_dedup.metrics import classification, load_labels, write_json
from so_dedup.pipeline.spark import cluster_questions, questions, score_pairs, spark_session, vectorize

out = Path("outputs/sql-cleaning").resolve()
source = out / "local"
labels = load_labels("evaluation/pilot_labels.csv")
dev = [label for label in labels if label.split == "dev"]
holdout = [label for label in labels if label.split == "test"]
label_ids = sorted({identifier for label in labels for identifier in label.pair})
audits = [(17870, 33797608), (1655599, 9526550)]
audit_ids = sorted({identifier for pair in audits for identifier in pair})
known_ids = sorted(set(label_ids) | set(audit_ids))
old_report = json.loads(Path("outputs/threshold-experiment/sweep.json").read_text(encoding="utf-8"))
old_operating_point = next(row for row in old_report["cluster_comparison"] if row["threshold"] == 0.35)
baseline_metadata = json.loads(Path("outputs/local/build.json").read_text(encoding="utf-8"))
baseline_retrieval = json.loads(Path("outputs/local/evaluation.json").read_text(encoding="utf-8"))
input_metadata = json.loads((source / "build.json").read_text(encoding="utf-8"))
holdout_retrieval = evaluate(source, labels)
scores = {
    (row["left_id"], row["right_id"]): row["score"]
    for row in rows(source, "candidates", filters=[("left_id", "in", label_ids), ("right_id", "in", label_ids)])
    if row["score"] is not None
}

def pair_metrics(split, threshold):
    return classification(split, lambda pair: scores.get(pair, -1) >= threshold)

def cluster_metrics(split, membership):
    return classification(split, lambda pair: membership[pair[0]] == membership[pair[1]])

previous_ids = {row["question_id"] for row in rows("outputs/local", "questions", ["question_id"])}
current_ids = {row["question_id"] for row in rows(source, "questions", ["question_id"])}
assert previous_ids == current_ids, "The baseline and new build use different questions."

experiment = {
    "questions": len(current_ids), "dev_labels": len(dev), "holdout_labels": len(holdout),
    "baseline": old_operating_point,
    "baseline_candidates": baseline_metadata["candidate_pairs"],
    "baseline_retrieval": {name: baseline_retrieval[name] for name in ("known_positive_candidate_recall", "three_field_recall_at_10")},
    "new_candidates": input_metadata["candidate_pairs"],
    "new_retrieval": {name: holdout_retrieval[name] for name in ("known_positive_candidate_recall", "three_field_recall_at_10")},
    "selection_rule": "Maximize dev cluster recall with precision >= 0.85; ties by precision then the higher threshold.",
    "pair_sweep": [{"threshold": mark / 100, "dev": pair_metrics(dev, mark / 100)} for mark in range(5, 91)],
    "cluster_sweep": [],
}

spark = spark_session("local[4]")
spark.sparkContext.setLogLevel("ERROR")
checkpoint = str(out / "checkpoints")
spark.sparkContext.setCheckpointDir(checkpoint)
try:
    sample = questions(spark, "so_questions_mysql.parquet", len(current_ids), label_ids).checkpoint(eager=True)
    assert {row.question_id for row in sample.select("question_id").collect()} == current_ids
    features = vectorize(sample).checkpoint(eager=True)
    candidate_table = spark.read.parquet(str(source / "candidates"))
    audit_frame = spark.createDataFrame(audits, "left_id long, right_id long")
    experiment["new_direct_audit_scores"] = [row.asDict() for row in score_pairs(audit_frame, features).collect()]
    experiment["cleaned_audit_titles"] = [row.asDict() for row in sample.where(
        F.col("question_id").isin(audit_ids)
    ).select("question_id", "title", "title_tokens").orderBy("question_id").collect()]
    write_json(out / "sweep.json", experiment)

    for mark in range(60, 23, -1):
        threshold = mark / 100
        clustered = cluster_questions(features, candidate_table, threshold, checkpoint).checkpoint(eager=True)
        if threshold == 0.35:
            fixed = spark.read.parquet(str(source / "clusters"))
            assert clustered.exceptAll(fixed).count() == fixed.exceptAll(clustered).count() == 0
        mapping = {row.question_id: row.cluster_id for row in clustered.where(
            F.col("question_id").isin(known_ids)
        ).select("question_id", "cluster_id").collect()}
        counts = clustered.where("question_id = representative_id").agg(
            F.count("*").alias("clusters"),
            F.count(F.when(F.col("cluster_size") > 1, True)).alias("multi_member"),
            F.max("cluster_size").alias("largest"),
        ).first().asDict()
        result = {
            "threshold": threshold,
            "dev_cluster": cluster_metrics(dev, mapping),
            "holdout_cluster": cluster_metrics(holdout, mapping),
            "holdout_pair": pair_metrics(holdout, threshold),
            "cluster_counts": counts,
            "audit_same_cluster": {f"{left}-{right}": mapping[left] == mapping[right] for left, right in audits},
        }
        experiment["cluster_sweep"].append(result)
        print(json.dumps(result), flush=True)
        write_json(out / "sweep.json", experiment)
        spark.catalog.clearCache()

    eligible = [row for row in experiment["cluster_sweep"] if (row["dev_cluster"]["precision"] or 0) >= 0.85]
    selected = max(eligible, key=lambda row: (
        row["dev_cluster"]["recall"], row["dev_cluster"]["precision"], row["threshold"]
    ), default=None)
    experiment["selected"] = selected
    experiment["cluster_sweep"].sort(key=lambda row: row["threshold"])
    write_json(out / "sweep.json", experiment)
    if selected:
        experiment_build = str(out / "selected-clusters")
        cluster_questions(features, candidate_table, selected["threshold"], checkpoint).write.mode(
            "overwrite"
        ).parquet(experiment_build)
        print("Chosen:", json.dumps(selected), flush=True)
finally:
    spark.stop()
