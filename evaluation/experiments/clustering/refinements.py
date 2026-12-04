"""Compare refinements of the weighted complete-link deduplication pipeline."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from so_dedup.pipeline.search import PAIR_PRECISION_TARGET, pair_metrics
from so_dedup.clustering.partition import candidate_label_scores
from so_dedup.similarity.fusion import FusionScorer, feature_weights
from so_dedup.similarity.weight_fit import fit_feature_weights
from so_dedup.retrieval.ranking import RankingFeatures
from so_dedup.clustering.complete_link import complete_link, unique_edges
from so_dedup.metrics import Label, classification, load_labels, write_json


BASE_WEIGHT = 0.75
WEIGHT_GRID = (0.65, 0.70, BASE_WEIGHT, 0.80, 0.85)
EDGE_BATCH = 32_768
SWEEP_BUDGET = 25_000


class Experiment:
    def __init__(self, args):
        build = json.loads((args.build / "build.json").read_text(encoding="utf-8"))
        table_root = args.build / build["table_root"]
        graph = args.candidates or table_root / "bm25-candidates.npz"
        with np.load(graph) as stored:
            self.ids, ranking = stored["ids"], stored["candidates"]
        questions = pq.read_table(table_root / "questions").sort_by("question_id").to_pylist()
        if not np.array_equal(self.ids, np.load(args.assets / "ids.npy")) or not np.array_equal(
            self.ids, [row["question_id"] for row in questions]
        ):
            raise ValueError("The graph, question table and embedding IDs must match.")
        if (ranking.ndim != 2 or len(ranking) != len(self.ids) or not np.issubdtype(ranking.dtype, np.integer)
                or np.any((ranking < -1) | (ranking >= len(self.ids)))
                or np.any(ranking == np.arange(len(self.ids))[:, None])):
            raise ValueError("The saved candidate graph contains invalid question offsets.")
        self.manifest_sha256 = build["manifest_sha256"]
        self.fusion = FusionScorer(RankingFeatures(questions), np.load(args.assets / "embeddings.npy"))
        self.codes, self.left, self.right = unique_edges(ranking)
        self.labels = load_labels(args.labels)
        external = json.loads(args.community_pairs.read_text(encoding="utf-8"))
        self.splits = {
            "development": [label for label in self.labels if label.split == "dev"],
            "test": [label for label in self.labels if label.split == "test"],
            "community": [Label(int(a), int(b), True, "test", "postlinks", "") for a, b in external],
        }
        self.locations = {int(identifier): offset for offset, identifier in enumerate(self.ids)}
        if any(identifier not in self.locations for labels in self.splits.values()
               for label in labels for identifier in label.pair):
            raise ValueError("A labeled pair contains a question outside the input graph.")
        history = json.loads(args.prior.read_text(encoding="utf-8"))
        self.threshold = next(row["threshold"] for row in history["unlimited"] if row["weight"] == BASE_WEIGHT)

    def scores(self, scorer):
        scores = np.empty(len(self.left), dtype=np.float32)
        for start in range(0, len(scores), EDGE_BATCH):
            batch = slice(start, start + EDGE_BATCH)
            scores[batch] = scorer(self.left[batch], self.right[batch])
        return scores

    def metrics(self, assignments):
        def same_cluster(pair):
            return bool(assignments[self.locations[pair[0]]] == assignments[self.locations[pair[1]]])

        report = {name: classification(labels, same_cluster) for name, labels in self.splits.items()}
        report["largest_cluster"] = int(np.unique(assignments, return_counts=True)[1].max())
        return report

    def cluster(self, scores, scorer, threshold, budget=None):
        start = perf_counter()
        assignments, counts = complete_link(len(self.ids), self.left, self.right, scores, scorer, threshold,
                                              max_extra_pairs=budget)
        return assignments, {**self.metrics(assignments), **counts, "threshold": threshold,
                             "seconds": perf_counter() - start, "extra_pair_budget": budget}

    def candidate_threshold(self, scores):
        judged = candidate_label_scores(self.ids, self.codes, scores, self.labels)
        return pair_metrics(self.labels, judged)["threshold"]

    def development_values(self, scorer):
        rows = self.splits["development"]
        if not rows:
            raise ValueError("Weight fitting and threshold selection require development pairs.")
        pairs = np.asarray([[self.locations[identifier] for identifier in row.pair] for row in rows], dtype=np.int64)
        return scorer(pairs[:, 0], pairs[:, 1])


def run_weights(experiment, report, output):
    anchor = feature_weights(BASE_WEIGHT)
    values = experiment.development_values(experiment.fusion.components)
    development = experiment.splits["development"]
    learned, fit = fit_feature_weights(values, [label.duplicate for label in development], anchor)
    report.update(fit={**fit, "weights": learned.tolist()}, sweep=[], unlimited=[])

    configurations = [(str(weight), experiment.fusion.scorer(weight)) for weight in WEIGHT_GRID]
    configurations.append(("trained", experiment.fusion.feature_scorer(learned)))

    # Compare the old threshold policy with an all-judged-development policy at the anchor.
    all_scores = experiment.development_values(experiment.fusion.scorer(BASE_WEIGHT))
    all_threshold = pair_metrics(development, dict(zip((label.pair for label in development),
                                                       map(float, all_scores), strict=True)))["threshold"]
    if all_threshold is not None and all_threshold != experiment.threshold:
        configurations.append(("0.75-full-development", experiment.fusion.scorer(BASE_WEIGHT)))

    for name, scorer in configurations:
        scores = experiment.scores(scorer)
        threshold = all_threshold if name == "0.75-full-development" else experiment.candidate_threshold(scores)
        if threshold is None:
            continue
        _, result = experiment.cluster(scores, scorer, threshold, SWEEP_BUDGET)
        report["sweep"].append({"configuration": name, **result})
        write_json(output, report)
        print(f"Completed weight trial {name}", flush=True)

    feasible = [row for row in report["sweep"] if (row["development"]["precision"] or 0) >= PAIR_PRECISION_TARGET]
    if feasible:
        winner = max(feasible, key=lambda row: (row["development"]["recall"], row["development"]["precision"],
                                                row["configuration"] == str(BASE_WEIGHT)))
        report["development_selected"] = winner["configuration"]
    else:
        report["development_selected"] = None
    for name in dict.fromkeys([str(BASE_WEIGHT), "0.75-full-development", "trained", report["development_selected"]]):
        row = next((row for row in report["sweep"] if row["configuration"] == name), None)
        if row is None:
            continue
        scorer = dict(configurations)[name]
        _, result = experiment.cluster(experiment.scores(scorer), scorer, row["threshold"])
        report["unlimited"].append({"configuration": name, **result})
        write_json(output, report)
        print(f"Completed unlimited weight trial {name}", flush=True)


def run(args):
    experiment = Experiment(args)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"case": args.case, "questions": len(experiment.ids), "manifest_sha256": experiment.manifest_sha256,
              "base_weight": BASE_WEIGHT}
    if args.case == "weights":
        run_weights(experiment, report, output)
    else:
        scorer = experiment.fusion.scorer(BASE_WEIGHT)
        scores = experiment.scores(scorer)
        if args.case == "pair":
            from evaluation.experiments.pairs.boundary_scores import CachedPairScorer

            scorer = CachedPairScorer(scorer, experiment.ids, args.pair_cache)
            scores = scorer.apply(experiment.codes, scores)
        labels, result = experiment.cluster(scores, scorer, experiment.threshold)
        report["complete_link"] = result
        if args.case == "refine":
            from so_dedup.clustering.refinement import refine_clusters

            start = perf_counter()
            refined, counts = refine_clusters(labels, experiment.left, experiment.right, scores, scorer,
                                               experiment.threshold)
            report["refined"] = {**experiment.metrics(refined), **counts, "seconds": perf_counter() - start}
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("refine", "semantic", "pair", "weights"))
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--community-pairs", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--pair-cache", type=Path)
    args = parser.parse_args()
    if args.case == "semantic" and args.candidates is None:
        parser.error("The semantic trial requires --candidates.")
    if args.case == "pair" and args.pair_cache is None:
        parser.error("The pair trial requires --pair-cache.")
    print(json.dumps(run(args), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
