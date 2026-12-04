#!/usr/bin/env python3
"""Command-line entry point for the local deduplication prototype."""

import argparse
import json
import os
import sys
from pathlib import Path

from so_dedup.metrics import load_labels
from so_dedup.similarity.profiles import DEFAULT_SCORER, PROFILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    build = subcommands.add_parser("build", help="Build Spark candidate, retrieval and cluster tables")
    build.add_argument("--questions", default="so_questions_mysql.parquet")
    build.add_argument("--master", default="local[4]")
    build.add_argument("--sample-size", type=int, default=5000)
    build.add_argument("--sample-ids", help="Use exactly the IDs in a file containing one question ID per line")
    build.add_argument("--shared-output", help="HDFS directory for result tables and checkpoints; --output keeps driver metadata")
    build.add_argument("--shuffle-partitions", type=int, help="Override the shuffle partition count")
    build.add_argument("--labels", help="CSV to include in the sample and calibrate on its dev split")
    build.add_argument("--include-id", type=int, action="append", default=[], help="Include a known ID in the sample")
    build.add_argument("--threshold", type=float, help="Use an explicit threshold instead of calibrating on dev labels")
    build.add_argument("--scorer", choices=PROFILES, default=DEFAULT_SCORER, help="Formula for pair scoring and cluster verification")
    bm25 = subcommands.add_parser("bm25-build", help="Build BM25 retrieval locally")
    bm25.add_argument("--questions", default="so_questions_mysql.parquet")
    bm25.add_argument("--sample-ids", help="Use exactly the IDs in this file")
    bm25.add_argument("--labels", help="Optional dev/test CSV for retrieval, pair and cluster metrics")
    bm25.add_argument("--complete-link", action="store_true", help="Build complete-link clusters from BM25 candidates")
    bm25.add_argument("--cluster-threshold", type=float, help="Override the development threshold for complete linkage")
    bm25.add_argument("--cluster-budget", type=int, help="Limit on-demand pair scores for complete linkage")
    bm25.add_argument("--output", default="outputs/bm25")
    query = subcommands.add_parser("query", help="Show an indexed question's neighbors and cluster")
    query.add_argument("--id", type=int, required=True)
    evaluate = subcommands.add_parser("evaluate", help="Evaluate the held-out labels")
    evaluate.add_argument("--labels", required=True)
    evaluate.add_argument("--semantic-model", help="Directory with tokenizer.json and model.onnx")
    evaluate.add_argument("--semantic-size", type=int, default=1000)
    pair_probe = subcommands.add_parser("pair-probe", help="Evaluate a small duplicate-question cross-encoder")
    pair_probe.add_argument("--labels", required=True)
    pair_probe.add_argument("--model", required=True, help="RoBERTa tokenizer.json and model.onnx directory")
    pair_probe.add_argument("--report", required=True, help="Output JSON path for the pair experiment")
    for command in (build, query, evaluate, pair_probe):
        command.add_argument("--output", default="outputs/local")
    args = parser.parse_args()

    try:
        if args.command == "build":
            if args.sample_size < 1 or any(identifier < 1 for identifier in args.include_id):
                raise ValueError("Sample size and included question IDs must be positive.")
            if args.threshold is not None and not 0 < args.threshold <= 1:
                raise ValueError("--threshold must be in (0, 1].")
            if args.shared_output and not args.shared_output.startswith("hdfs://"):
                raise ValueError("--shared-output must be an hdfs:// URI.")
            if args.shuffle_partitions is not None and args.shuffle_partitions < 1:
                raise ValueError("--shuffle-partitions must be positive.")
            from so_dedup.pipeline.spark import build as build_tables, spark_session

            labels = load_labels(args.labels) if args.labels else []
            os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
            spark = spark_session(args.master, shuffle_partitions=args.shuffle_partitions)
            try:
                result = build_tables(spark, args, labels)
            finally:
                spark.stop()
        elif args.command == "query":
            from so_dedup.pipeline.results import query as run_query

            result = run_query(args.output, args.id)
        elif args.command == "bm25-build":
            from so_dedup.pipeline.search import build as build_bm25

            result = build_bm25(args.questions, args.sample_ids, args.output,
                                load_labels(args.labels) if args.labels else [], complete_link=args.complete_link,
                                cluster_threshold=args.cluster_threshold, cluster_budget=args.cluster_budget)
        elif args.command == "evaluate":
            if args.semantic_size < 2:
                raise ValueError("Semantic sample size must be at least two.")
            metadata = json.loads((Path(args.output) / "build.json").read_text(encoding="utf-8"))
            labels = load_labels(args.labels)
            if metadata.get("method") == "bm25":
                if args.semantic_model:
                    raise ValueError("--semantic-model requires a Spark build output.")
                from so_dedup.pipeline.search import evaluate as evaluate_bm25

                result = evaluate_bm25(args.output, labels)
            else:
                from so_dedup.pipeline.results import evaluate as run_evaluation

                result = run_evaluation(args.output, labels, args.semantic_model, args.semantic_size)
        else:
            from evaluation.experiments.pairs.probe import evaluate_pair_probe

            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            result = evaluate_pair_probe(args.output, load_labels(args.labels), args.model, args.report)
            result = {name: result[name] for name in ("baseline", "winner_by_development_pairs", "seconds")}
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
