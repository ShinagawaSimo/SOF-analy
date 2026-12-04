"""Cache cross-encoder scores for a frozen subset of complete-link candidates."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from scipy.special import logit

from so_dedup.pipeline.search import pair_metrics
from so_dedup.similarity.fusion import FusionScorer
from so_dedup.retrieval.ranking import RankingFeatures
from so_dedup.clustering.complete_link import unique_edges
from so_dedup.metrics import Label, classification, load_labels, write_json
from so_dedup.similarity.cross_encoder import PairCrossEncoder
from so_dedup.text import visible_body


def pair_codes(left, right, size):
    return np.minimum(left, right).astype(np.int64) * size + np.maximum(left, right)


class CachedPairScorer:
    """Replace base scores for a stable set of unordered question pairs."""

    def __init__(self, base_scorer, question_ids, cache_path):
        self.base_scorer = base_scorer
        with np.load(cache_path) as archive:
            if not np.array_equal(question_ids, archive["ids"]):
                raise ValueError("Cached cross-encoder scores belong to different question IDs.")
            self.codes, self.scores = archive["codes"], archive["scores"]
        self.size = len(question_ids)
        if (self.codes.ndim != 1 or self.codes.shape != self.scores.shape
                or not np.issubdtype(self.codes.dtype, np.integer)
                or np.any(self.codes[:-1] >= self.codes[1:])
                or np.any(self.codes < 0) or np.any(self.codes >= self.size ** 2)
                or not np.all(np.isfinite(self.scores))):
            raise ValueError("Invalid or unsorted cross-encoder score cache.")

    def apply(self, codes, base_scores):
        """Overlay cached scores on the supplied packed pair scores."""
        result = np.array(base_scores, copy=True)
        if not len(self.codes):
            return result
        positions = np.searchsorted(self.codes, codes).clip(max=len(self.codes) - 1)
        matches = self.codes[positions] == codes
        result[matches] = self.scores[positions[matches]]
        return result

    def __call__(self, left, right):
        return self.apply(pair_codes(left, right, self.size), self.base_scorer(left, right))


def closest_pairs(codes, scores, threshold, budget):
    """Choose a deterministic set of candidate pairs nearest the cutoff."""
    return np.sort(codes[np.lexsort((codes, np.abs(scores - threshold)))[:budget]])


def metrics_at(labels, scores, threshold):
    return classification(labels, lambda pair: bool(scores[pair] >= threshold))


@dataclass(frozen=True)
class BoundaryBlend:
    weight: float
    margin: float
    base_threshold: float
    cross_threshold: float

    def score(self, base, cross):
        """Align log odds at the cutoff and interpolate inside a narrow band."""
        result = base.copy()
        eligible = np.abs(base - self.base_threshold) <= self.margin
        if not self.weight or not np.any(eligible):
            return result
        scores = np.clip(cross[eligible], 1e-8, 1 - 1e-7)
        difference = np.clip(logit(scores) - logit(self.cross_threshold), -4, 4)
        aligned = self.base_threshold + self.margin * difference / 4
        result[eligible] = (1 - self.weight) * base[eligible] + self.weight * aligned
        return result


def select_blend(development, base, cross, base_threshold):
    cross_metrics = pair_metrics(development, {pair: float(score) for pair, score in cross.items()})
    cross_threshold = cross_metrics["threshold"]
    if cross_threshold is None:
        return BoundaryBlend(0.0, 0.0, base_threshold, 0.5), cross_metrics["development"], []
    cross_threshold = float(np.clip(cross_threshold, 1e-8, 1 - 1e-7))

    pairs = [label.pair for label in development]
    base_values = np.asarray([base[pair] for pair in pairs], dtype=np.float32)
    cross_values = np.asarray([cross[pair] for pair in pairs], dtype=np.float32)
    baseline = metrics_at(development, base, base_threshold)
    trials = []
    for margin in (0.01, 0.02, 0.04, 0.08):
        for weight in (0.25, 0.5, 0.75):
            blend = BoundaryBlend(weight, margin, base_threshold, cross_threshold)
            mixed = blend.score(base_values, cross_values)
            metrics = metrics_at(development, dict(zip(pairs, mixed, strict=True)), base_threshold)
            trials.append({"weight": weight, "margin": margin, **metrics})
    eligible = [trial for trial in trials if trial["tp"] > baseline["tp"] and trial["fp"] <= baseline["fp"]]
    if eligible:
        selection = max(eligible, key=lambda trial: (trial["tp"], -trial["fp"], -trial["margin"], -trial["weight"]))
        weight, margin = selection["weight"], selection["margin"]
    else:
        weight, margin = 0.0, 0.0
    return BoundaryBlend(weight, margin, base_threshold, cross_threshold), cross_metrics["development"], trials


def measure_cache(codes, candidate_codes, base, mixed, threshold, labeled_codes, output, question_ids):
    positions = np.searchsorted(candidate_codes, codes)
    base_positive = base[positions] >= threshold
    mixed_positive = mixed >= threshold
    np.savez(output, ids=question_ids, codes=codes, scores=mixed)
    return {
        "path": str(output), "scored_pairs": len(codes),
        "promotions": int(np.count_nonzero(~base_positive & mixed_positive)),
        "demotions": int(np.count_nonzero(base_positive & ~mixed_positive)),
        "labeled_overlap": int(np.count_nonzero(np.isin(codes, labeled_codes))),
    }


def infer_selected(model, selected, questions):
    size = len(questions)
    left, right = selected // size, selected % size
    texts = {}
    for offset in np.unique(np.r_[left, right]):
        question = questions[offset]
        title = question.get("title") or ""
        body = visible_body(question.get("body_html") or "")[:1400]
        texts[offset] = f"{title}\n{body}" if body else title
    pairs = [(texts[first], texts[second]) for first, second in zip(left, right, strict=True)]
    return np.asarray(model.predict(pairs, max_tokens=96), dtype=np.float32)


def run(build_directory, assets, labels_path, community_path, model_path, output,
        threshold, global_budget=1000, targeted_budget=1000):
    if min(global_budget, targeted_budget) < 0:
        raise ValueError("Cross-encoder budgets must be nonnegative.")
    build = json.loads((build_directory / "build.json").read_text(encoding="utf-8"))
    tables = build_directory / build["table_root"]
    with np.load(tables / "bm25-candidates.npz") as saved:
        ids, candidates = saved["ids"], saved["candidates"]
    questions = pq.read_table(tables / "questions").sort_by("question_id").to_pylist()
    if not np.array_equal(ids, np.load(assets / "ids.npy")) or not np.array_equal(
        ids, [question["question_id"] for question in questions]
    ):
        raise ValueError("Embeddings and candidates must use the same question order.")

    labels = load_labels(labels_path)
    development = [label for label in labels if label.split == "dev"]
    test = [label for label in labels if label.split == "test"]
    community = [Label(*sorted((int(left), int(right))), True, "test", "postlinks", "")
                 for left, right in json.loads(community_path.read_text(encoding="utf-8"))]
    judged = [*labels, *community]
    locations = {int(identifier): offset for offset, identifier in enumerate(ids)}
    judged_pairs = sorted({label.pair for label in judged})
    judged_codes = np.array([locations[left] * len(ids) + locations[right] for left, right in judged_pairs])

    features = RankingFeatures(questions)
    scorer = FusionScorer(features, np.load(assets / "embeddings.npy")).scorer(0.75)
    start = perf_counter()
    model = PairCrossEncoder(model_path)
    judged_cross = infer_selected(model, judged_codes, questions)
    diagnostic_seconds = perf_counter() - start
    judged_base = scorer(judged_codes // len(ids), judged_codes % len(ids))
    blend, cross_development, trials = select_blend(
        development, dict(zip(judged_pairs, judged_base, strict=True)),
        dict(zip(judged_pairs, judged_cross, strict=True)), threshold,
    )
    base_by_pair = dict(zip(judged_pairs, judged_base, strict=True))
    mixed_by_pair = dict(zip(judged_pairs, blend.score(judged_base, judged_cross), strict=True))
    cross_by_pair = dict(zip(judged_pairs, judged_cross, strict=True))

    output.mkdir(parents=True, exist_ok=True)
    report = {
        "questions": len(ids), "lexical_weight": 0.75, "base_threshold": threshold,
        "model": "cross-encoder/quora-distilroberta-base", "model_path": str(model_path),
        "revision": (model_path / "revision.txt").read_text(encoding="utf-8").strip(),
        "max_tokens": 96, "judged_unique_pairs": len(judged_codes), "diagnostic_seconds": diagnostic_seconds,
        "cross_threshold": blend.cross_threshold, "cross_development": cross_development,
        "chosen_cross_weight": blend.weight, "chosen_boundary_margin": blend.margin, "development_trials": trials,
        "judged_pair_diagnostic": {
            name: {"base": metrics_at(split, base_by_pair, threshold),
                   "cross": metrics_at(split, cross_by_pair, blend.cross_threshold),
                   "mixed": metrics_at(split, mixed_by_pair, threshold)}
            for name, split in (("development", development), ("test", test), ("community", community))
        },
        "caches": {},
    }
    report_path = output / "cross-scores.json"
    write_json(report_path, report)
    if blend.weight and (global_budget or targeted_budget):
        codes, left, right = unique_edges(candidates)
        base = np.empty(len(codes), dtype=np.float32)
        for start in range(0, len(codes), 65_536):
            batch = slice(start, start + 65_536)
            base[batch] = scorer(left[batch], right[batch])
        global_codes = closest_pairs(codes, base, threshold, global_budget)
        query_offsets = np.unique(np.r_[judged_codes // len(ids), judged_codes % len(ids)])
        near_queries = np.isin(left, query_offsets) | np.isin(right, query_offsets)
        targeted_codes = closest_pairs(codes[near_queries], base[near_queries], threshold, targeted_budget)
        selected = np.union1d(global_codes, targeted_codes)
        start = perf_counter()
        cross = infer_selected(model, selected, questions)
        report["cache_inference_seconds"] = perf_counter() - start
        report["cache_scored_unique_pairs"] = len(selected)
        for name, chosen in (("global", global_codes), ("targeted", targeted_codes)):
            known = base[np.searchsorted(codes, chosen)]
            mixed = blend.score(known, cross[np.searchsorted(selected, chosen)])
            report["caches"][name] = measure_cache(chosen, codes, base, mixed, threshold, judged_codes,
                                                  output / f"cross-gated-{name}.npz", ids)
        write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--community-pairs", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--global-budget", type=int, default=1000)
    parser.add_argument("--targeted-budget", type=int, default=1000)
    args = parser.parse_args()
    result = run(args.build, args.assets, args.labels, args.community_pairs, args.model, args.output,
                 args.threshold, args.global_budget, args.targeted_budget)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
