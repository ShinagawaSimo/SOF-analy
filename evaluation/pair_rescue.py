"""Test whether a narrow cross-encoder review window improves the existing clusters."""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from so_dedup.pipeline.results import rows
from so_dedup.metrics import classification, load_labels, write_json
from evaluation.experiments.pairs.probe import select_rescue_threshold
from so_dedup.similarity.cross_encoder import PairCrossEncoder, question_input


def pair_key(left, right):
    return (min(left, right), max(left, right))


def rescue_singletons(membership, rescues):
    """Keep existing groups intact and allow direct, non-chaining singleton insertions."""
    sizes = Counter(membership.values())
    proposals = {}
    for left, right, model_score, lexical_score in rescues:
        for question, target in ((left, right), (right, left)):
            if sizes[membership[question]] == 1 and membership[target] == target:
                proposals.setdefault(question, []).append((model_score, lexical_score, -target))
    best = {question: -max(choices)[2] for question, choices in proposals.items()}
    result = dict(membership)
    for question, target in best.items():
        if sizes[target] > 1:
            result[question] = target
        elif best.get(target) == question:
            result[question] = min(question, target)
    return result


class BorderlineRescue:
    def __init__(self, model, titles, cached, lower_bound, lexical_threshold, model_threshold):
        self.model = model
        self.titles = titles
        self.cached = cached
        self.lower_bound = lower_bound
        self.lexical_threshold = lexical_threshold
        self.model_threshold = model_threshold

    def adjust(self, scored):
        from pyspark.sql import functions as F

        band = scored.where((F.col("score") >= self.lower_bound) & (F.col("score") < self.lexical_threshold))
        candidates = [(row.left_id, row.right_id) for row in band.select("left_id", "right_id").collect()]
        missing = sorted({pair_key(left, right) for left, right in candidates} - self.cached.keys())
        print(f"Checking {len(candidates)} borderline pairs ({len(missing)} new model evaluations).", flush=True)
        examples = [(self.titles[left], self.titles[right]) for left, right in missing]
        self.cached.update(zip(missing, self.model.predict(examples, max_tokens=96, batch_size=32), strict=True))
        approved = [(left, right, self.cached[pair_key(left, right)]) for left, right in candidates
                    if self.cached[pair_key(left, right)] >= self.model_threshold]
        decisions = scored.sparkSession.createDataFrame(
            approved, "left_id long, right_id long, model_score double"
        ).withColumn("rescued", F.lit(True))
        result = scored.join(F.broadcast(decisions), ["left_id", "right_id"], "left").withColumn(
            "rescued", F.coalesce("rescued", F.lit(False))
        )
        return result.withColumn("lexical_score", F.col("score")).withColumn(
            "score", F.when(F.col("rescued"), F.lit(self.lexical_threshold)).otherwise(F.col("score"))
        )


def evaluate_rescue(args):
    from pyspark.sql import functions as F
    from so_dedup.pipeline.spark import cluster_questions, questions, spark_session, vectorize

    start = time.monotonic()
    build = Path(args.build).resolve()
    probe = json.loads(Path(args.probe).read_text(encoding="utf-8"))
    if Path(probe["source_build"]).resolve() != build:
        raise ValueError("The probe and the rescue experiment must use the same candidate build.")
    meta = json.loads((build / "build.json").read_text(encoding="utf-8"))
    threshold = meta["threshold"]
    if threshold is None or not 0 <= args.lower_bound < threshold:
        raise ValueError("The review band's lower bound must be below the lexical threshold.")
    revision_file = Path(args.model) / "revision.txt"
    if probe["model_revision"] and (
        not revision_file.exists() or revision_file.read_text(encoding="utf-8").strip() != probe["model_revision"]
    ):
        raise ValueError("Use the same model revision as the pair probe.")
    labels = load_labels(args.labels)
    dev = [label for label in labels if label.split == "dev"]
    labelled = {tuple(item["pair"]): item for item in probe["pair_scores"]}
    if any(labelled.get(label.pair, {}).get("duplicate") != label.duplicate
           or labelled[label.pair]["split"] != label.split for label in labels):
        raise ValueError("The rescue labels must match the original probe labels.")
    lexical = {key: row["lexical"] for key, row in labelled.items() if row["lexical"] is not None}
    cached = {key: row["title"] for key, row in labelled.items() if row["title"] is not None}
    gate = select_rescue_threshold(dev, lexical, cached, threshold, args.lower_bound)
    if gate is None:
        return {"status": "no_development_gain_at_unchanged_false_positives", "band_lower": args.lower_bound}

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    titles = {row["question_id"]: question_input(row, False) for row in rows(build, "questions", ["question_id", "title"])}
    previous_membership = {row["question_id"]: row["cluster_id"] for row in rows(build, "clusters")}
    sample_ids = sorted({question for label in labels for question in label.pair})
    model = PairCrossEncoder(args.model)
    gate_model = BorderlineRescue(model, titles, cached, args.lower_bound, threshold, gate["threshold"])
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = spark_session("local[4]")
    spark.sparkContext.setLogLevel("ERROR")
    checkpoint = str(output / "checkpoints")
    spark.sparkContext.setCheckpointDir(checkpoint)
    try:
        cleaned = questions(spark, args.questions, meta["questions"], sample_ids).checkpoint(eager=True)
        if {row.question_id for row in cleaned.select("question_id").collect()} != titles.keys():
            raise ValueError("The re-created sample differs from the candidate build.")
        features = vectorize(cleaned).checkpoint(eager=True)
        original = spark.read.parquet(str(build / "candidates"))
        adjusted = gate_model.adjust(original).checkpoint(eager=True)
        promoted = adjusted.where("rescued").select("left_id", "right_id", "model_score", "lexical_score").collect()
        updated = cluster_questions(
            features, adjusted, threshold, checkpoint, meta["scorer"], adjust_review=gate_model.adjust,
        ).checkpoint(eager=True)
        updated.write.mode("overwrite").parquet(str(output / "clusters"))
        current_membership = {row.question_id: row.cluster_id for row in updated.select("question_id", "cluster_id").collect()}
        guarded_membership = rescue_singletons(previous_membership, promoted)
        guarded_sizes = Counter(guarded_membership.values())
        spark.createDataFrame(
            [(question, rep, rep, guarded_sizes[rep]) for question, rep in guarded_membership.items()],
            "question_id long, representative_id long, cluster_id long, cluster_size long",
        ).write.mode("overwrite").parquet(str(output / "guarded-clusters"))
    finally:
        spark.stop()

    summaries = {}
    for split in ("dev", "test"):
        selection = [label for label in labels if label.split == split]
        summaries[split] = {
            "baseline": classification(selection, lambda pair: previous_membership[pair[0]] == previous_membership[pair[1]]),
            "rescue": classification(selection, lambda pair: current_membership[pair[0]] == current_membership[pair[1]]),
            "singleton_rescue": classification(selection, lambda pair: guarded_membership[pair[0]] == guarded_membership[pair[1]]),
            "pair_differences": [dict(pair=label.pair, duplicate=label.duplicate, note=label.note)
                                 for label in selection if
                                 (previous_membership[label.left] == previous_membership[label.right]) !=
                                 (current_membership[label.left] == current_membership[label.right])],
            "singleton_pair_differences": [dict(pair=label.pair, duplicate=label.duplicate, note=label.note)
                                           for label in selection if
                                           (previous_membership[label.left] == previous_membership[label.right]) !=
                                           (guarded_membership[label.left] == guarded_membership[label.right])],
        }
    return {
        "status": "complete", "questions": len(current_membership), "candidate_pairs": meta["candidate_pairs"],
        "band_lower": args.lower_bound, "band_upper_exclusive": threshold, "model_gate": gate,
        "promoted_candidate_edges": len(promoted), "evaluated_model_pairs": len(cached),
        "singleton_membership_changes": sum(guarded_membership[key] != value for key, value in previous_membership.items()),
        "cluster_results": summaries, "seconds": round(time.monotonic() - start, 2),
    }


def evaluate_guarded_only(args):
    """Score exported borderline candidates and keep all existing multi-member clusters."""
    import socket

    import pyarrow as pa
    import pyarrow.parquet as pq

    start = time.monotonic()
    build = Path(args.build)
    metadata = json.loads((build / "build.json").read_text(encoding="utf-8"))
    cutoff = metadata["threshold"]
    if cutoff is None or not 0 <= args.lower_bound < cutoff or not 0 < args.model_threshold <= 1:
        raise ValueError("Specify a valid review band and frozen model threshold.")
    labels = load_labels(args.labels)
    membership = {row["question_id"]: row["cluster_id"] for row in rows(build, "clusters")}
    sizes = Counter(membership.values())
    titles = {row["question_id"]: row["title"] for row in rows(build, "questions", ["question_id", "title"])}
    if set(titles) != set(membership) or len(membership) != metadata["questions"]:
        raise ValueError("The exported questions and clusters do not describe the same sample.")
    band = rows(build, "candidates", ["left_id", "right_id", "score"],
                [("score", ">=", args.lower_bound), ("score", "<", cutoff)])
    eligible = []
    for row in band:
        left, right = row["left_id"], row["right_id"]
        left_can_join = sizes[membership[left]] == 1 and membership[right] == right
        right_can_join = sizes[membership[right]] == 1 and membership[left] == left
        if left_can_join or right_can_join:
            eligible.append((left, right, row["score"]))
    # Sorting makes minibatch padding and output order repeatable across Parquet exports.
    eligible.sort()
    score_start = time.monotonic()
    model = PairCrossEncoder(args.model)
    scores = model.predict([(titles[left], titles[right]) for left, right, _ in eligible], max_tokens=96, batch_size=32)
    model_seconds = round(time.monotonic() - score_start, 3)
    promoted = [(left, right, prediction, lexical) for (left, right, lexical), prediction in zip(eligible, scores, strict=True)
                if prediction >= args.model_threshold]
    updated = rescue_singletons(membership, promoted)
    if any(updated[question] != rep for question, rep in membership.items() if sizes[rep] > 1):
        raise RuntimeError("Model review changed an existing multi-member cluster.")
    cluster_sizes = Counter(updated.values())
    cluster_dir = Path(args.output) / "guarded-clusters"
    cluster_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([
        dict(question_id=question, representative_id=rep, cluster_id=rep, cluster_size=cluster_sizes[rep])
        for question, rep in sorted(updated.items())
    ]), cluster_dir / "part-00000.parquet")
    ids = sorted({item for label in labels for item in label.pair})
    lexical = {(row["left_id"], row["right_id"]): row["score"] for row in rows(
        build, "candidates", ["left_id", "right_id", "score"], [("left_id", "in", ids), ("right_id", "in", ids)]
    ) if row["score"] is not None}
    promoted_ids = {(left, right) for left, right, _, _ in promoted}
    report = {}
    for split in ("dev", "test"):
        selection = [label for label in labels if label.split == split]
        report[split] = {
            "baseline": classification(selection, lambda pair: membership[pair[0]] == membership[pair[1]]),
            "guarded": classification(selection, lambda pair: updated[pair[0]] == updated[pair[1]]),
            "reviewed_pair_decisions": classification(selection, lambda pair: lexical.get(pair, -1) >= cutoff or pair in promoted_ids),
            "changed_pairs": [dict(pair=label.pair, duplicate=label.duplicate, note=label.note) for label in selection
                              if (membership[label.left] == membership[label.right]) !=
                              (updated[label.left] == updated[label.right])],
        }
    return {
        "status": "complete", "mode": "guarded-only", "hostname": socket.gethostname(),
        "questions": len(updated), "band": [args.lower_bound, cutoff], "model_threshold": args.model_threshold,
        "band_pairs": len(band), "evaluated_model_pairs": len(eligible), "promoted_candidate_edges": len(promoted),
        "singleton_membership_changes": sum(updated[question] != rep for question, rep in membership.items()),
        "preserves_existing_multi_member_clusters": True, "model_seconds": model_seconds,
        "seconds": round(time.monotonic() - start, 3), "cluster_results": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", default="outputs/scoring-experiment/local")
    parser.add_argument("--probe", default="outputs/pair-model/pair-probe.json")
    parser.add_argument("--questions", default="so_questions_mysql.parquet")
    parser.add_argument("--labels", default="evaluation/pilot_labels.csv")
    parser.add_argument("--model", default="models/quora-distilroberta-base")
    parser.add_argument("--lower-bound", type=float, default=0.30)
    parser.add_argument("--output", default="outputs/pair-model/rescue")
    parser.add_argument("--guarded-only", action="store_true", help="Read local exported Parquet and avoid Spark")
    parser.add_argument("--model-threshold", type=float, default=0.02, help="Frozen threshold for --guarded-only")
    args = parser.parse_args()
    report = evaluate_guarded_only(args) if args.guarded_only else evaluate_rescue(args)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    write_json(Path(args.output) / "metrics.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
