import json
from pathlib import Path

from pyspark.sql import functions as F
from so_dedup.pipeline.results import rows
from so_dedup.metrics import classification, load_labels, write_json
from so_dedup.pipeline.spark import cluster_questions, questions, spark_session, vectorize

source = Path("outputs/local").resolve()
output = Path("outputs/threshold-experiment").resolve()
output.mkdir(parents=True, exist_ok=True)
labels = load_labels("evaluation/pilot_labels.csv")
dev = [label for label in labels if label.split == "dev"]
test = [label for label in labels if label.split == "test"]
label_ids = sorted({question for label in labels for question in label.pair})
audit = (17870, 33797608)
review_ids = sorted(set(label_ids).union(audit))

label_scores = {
    (row["left_id"], row["right_id"]): row["score"]
    for row in rows(source, "candidates", filters=[("left_id", "in", label_ids), ("right_id", "in", label_ids)])
    if row["score"] is not None
}
sweep = []
for i in range(5, 91):
    threshold = i / 100
    def predicts(pair):
        return label_scores.get(pair, -1) >= threshold
    sweep.append({"threshold": threshold, "dev_pair_metrics": classification(dev, predicts)})
valid = [row for row in sweep if (row["dev_pair_metrics"]["precision"] or 0) >= 0.85]
selected = max(valid, key=lambda row: (row["dev_pair_metrics"]["recall"], row["threshold"]))["threshold"]
print("Threshold chosen using dev pairs:", selected, flush=True)
previous = json.loads((output / "sweep.json").read_text(encoding="utf-8"))
cluster_results = previous["cluster_comparison"]
thresholds_already_run = {entry["threshold"] for entry in cluster_results}

spark = spark_session("local[4]")
spark.sparkContext.setLogLevel("ERROR")
checkpoint = str(output / "checkpoints")
spark.sparkContext.setCheckpointDir(checkpoint)
try:
    stored = spark.read.parquet(str(source / "questions")).select("question_id")
    sample_ids = set(row.question_id for row in stored.collect())
    clean = questions(spark, "so_questions_mysql.parquet", len(sample_ids), label_ids).checkpoint(eager=True)
    actual = set(row.question_id for row in clean.select("question_id").collect())
    assert actual == sample_ids, "Reproduced feature sample differs from the original run."
    features = vectorize(clean).checkpoint(eager=True).persist()
    scores = spark.read.parquet(str(source / "candidates")).persist()
    features.count()
    scores.count()
    to_validate = sorted({mark / 100 for mark in range(31, 55)} - thresholds_already_run, reverse=True)
    for threshold in to_validate:
        clustered = cluster_questions(features, scores, threshold, checkpoint).checkpoint(eager=True)
        counts = clustered.where("question_id = representative_id").agg(
            F.count("*").alias("clusters"),
            F.count(F.when(F.col("cluster_size") > 1, True)).alias("multi_member"),
            F.max("cluster_size").alias("largest"),
        ).first().asDict()
        mapping = {row.question_id: row.cluster_id for row in clustered.where(
            F.col("question_id").isin(review_ids)
        ).select("question_id", "cluster_id").collect()}
        def same_cluster(pair):
            return mapping[pair[0]] == mapping[pair[1]]
        if threshold == 0.55:
            original = spark.read.parquet(str(source / "clusters"))
            assert clustered.exceptAll(original).count() == 0
            assert original.exceptAll(clustered).count() == 0
        record = {
            "threshold": threshold,
            "test_pair_metrics": classification(test, lambda pair: label_scores.get(pair, -1) >= threshold),
            "dev_cluster_metrics": classification(dev, same_cluster),
            "test_cluster_metrics": classification(test, same_cluster),
            "cluster_counts": counts,
            "known_outside_split_false_merge_17870_33797608": same_cluster(audit),
        }

        cluster_results.append(record)
        print(json.dumps(record), flush=True)
        spark.catalog.clearCache()
        write_json(output / "sweep.json", {
            "selected_threshold": selected, "dev_pair_sweep": sweep, "cluster_comparison": cluster_results
        })
finally:
    spark.stop()
passing = [
    row for row in cluster_results if (row["dev_cluster_metrics"]["precision"] or 0) >= 0.85
]
best = max(passing, key=lambda row: (
    row["dev_cluster_metrics"]["recall"], row["dev_cluster_metrics"]["precision"], row["threshold"]
))
write_json(output / "sweep.json", {
    "pair_only_selected_threshold": selected,
    "selected_threshold": best["threshold"],
    "selection_rule": "Maximize development-set cluster recall at precision >= 0.85; break ties by precision and then higher threshold.",
    "dev_pair_sweep": sweep,
    "cluster_comparison": sorted(cluster_results, key=lambda row: row["threshold"]),
})
print("Final cluster operating point:", json.dumps(best), flush=True)
