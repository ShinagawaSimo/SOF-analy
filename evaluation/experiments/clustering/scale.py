"""Compare supervised pair scoring and signed-edge clustering on fixed retrieval results."""

import argparse
from collections import Counter
from heapq import heapify, heappop, heappush
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from evaluation.experiments.retrieval.scale import encode, recall_report, sample
from so_dedup.clustering.complete_link import unique_edges
from so_dedup.metrics import Label, classification, load_labels, write_json
from so_dedup.retrieval.index import text_matrices


def find(parents, question):
    while parents.get(question, question) != question:
        previous = parents[question]
        parents[question] = parents.get(previous, previous)
        question = parents[question]
    return question


def community_pairs(table, source, sample_ids, evaluation_labels):
    """Keep entire observed duplicate groups outside the training corpus."""
    ids = set(pq.read_table(source, columns=["question_id"])["question_id"].to_pylist())
    parents = {}
    positive = table.filter(pc.equal(table["LinkTypeId"], 3))
    for left, right in zip(positive["PostId"].to_pylist(), positive["RelatedPostId"].to_pylist(), strict=True):
        a, b = find(parents, left), find(parents, right)
        if a != b:
            parents[max(a, b)] = min(a, b)
    fixed = set(sample_ids)
    blocked = {find(parents, identifier) for identifier in fixed}
    pilot = {find(parents, identifier) for label in evaluation_labels for identifier in label.pair}
    official_test, examples = set(), {0: set(), 1: set()}
    for batch in table.to_batches(max_chunksize=65536):
        columns = [column.to_pylist() for column in batch.columns]
        for left, right, link_type in zip(*columns, strict=True):
            if left == right or left not in ids or right not in ids:
                continue
            a, b = find(parents, left), find(parents, right)
            pair = (min(left, right), max(left, right))
            if link_type == 3 and left in fixed and right in fixed and a not in pilot and b not in pilot:
                official_test.add(pair)
            if a in blocked or b in blocked:
                continue
            if link_type == 3:
                examples[1].add(pair)
            elif link_type == 1 and a != b:
                examples[0].add(pair)

    rng = np.random.default_rng(42)
    size = min(5000, len(examples[0]), len(examples[1]))
    if size < 20:
        raise ValueError(f"Too few disjoint community training pairs: {size}")
    chosen = {}
    for target, pairs in examples.items():
        pairs = sorted(pairs)
        chosen[target] = [pairs[index] for index in rng.choice(len(pairs), size=size, replace=False)]
    return chosen, [Label(left, right, True, "test", "postlinks", "") for left, right in sorted(official_test)], {
        "available_positive_pairs": len(examples[1]), "available_ordinary_links": len(examples[0]),
        "n_train_positive": size, "n_train_weak_negative": size, "external_test_positive_pairs": len(official_test),
    }


def load_training_posts(source, ids):
    selected = []
    parquet = pq.ParquetFile(source)
    wanted = pa.array(sorted(ids), type=pa.int64())
    columns = ["question_id", "title", "body_html", "tags"]
    for batch in parquet.iter_batches(batch_size=16384, columns=columns):
        selected.extend(batch.filter(pc.is_in(batch["question_id"], value_set=wanted)).to_pylist())
    assert {row["question_id"] for row in selected} == ids
    return sorted(selected, key=lambda row: row["question_id"])


class PairFeatures:
    def __init__(self, questions, embeddings):
        title, body = text_matrices(questions)
        self.title = TfidfTransformer().fit_transform(title).tocsr()
        self.body = TfidfTransformer().fit_transform(body).tocsr()
        self.vectors = embeddings
        self.tags = MultiLabelBinarizer(sparse_output=True).fit_transform(
            [[tag for tag in (row["tags"] or []) if tag != "mysql"] for row in questions]
        ).tocsr()
        self.tag_count = np.asarray(self.tags.sum(axis=1)).ravel()

    def calculate(self, left, right):
        title = np.asarray(self.title[left].multiply(self.title[right]).sum(axis=1)).ravel()
        body = np.asarray(self.body[left].multiply(self.body[right]).sum(axis=1)).ravel()
        shared = np.asarray(self.tags[left].multiply(self.tags[right]).sum(axis=1)).ravel()
        tags = shared / np.maximum(1, self.tag_count[left] + self.tag_count[right] - shared)
        semantic = np.einsum("ij,ij->i", self.vectors[left], self.vectors[right])
        return np.column_stack((title, body, tags, semantic, np.minimum(title, body)))


def cutoff(labels, scores, candidates):
    choices = np.unique(scores[candidates])
    evaluations = [
        {"threshold": float(t), **classification(labels, lambda key: bool(decisions[key]))}
        for t in choices
        for decisions in [dict(zip((label.pair for label in labels), (scores >= t) & candidates, strict=True))]
    ]
    adequate = [point for point in evaluations if (point["precision"] or 0) >= 0.85]
    chosen = max(adequate or evaluations, key=lambda x: (x["recall"] if adequate else x["f1"],
                                                        x["precision"] or 0, x["threshold"]))
    return chosen, bool(adequate)


def predict_scores(features, learner, left, right):
    supervised = np.empty(len(left), dtype=np.float32)
    lexical = np.empty(len(left), dtype=np.float32)
    for first in range(0, len(left), 16000):
        group = slice(first, first + 16000)
        signals = features.calculate(left[group], right[group])
        supervised[group] = learner.predict_proba(signals)[:, 1]
        lexical[group] = 0.70 * signals[:, 0] + 0.25 * signals[:, 1] + 0.05 * signals[:, 2]
    return supervised, lexical


def threshold_components(size, left, right, positive):
    graph = coo_matrix((np.ones(positive.sum(), dtype=np.int8), (left[positive], right[positive])),
                       shape=(size, size)).tocsr()
    return connected_components(graph, directed=False, return_labels=True)[1]


def signed_clustering(size, left, right, margins, components):
    """Greedy agglomeration for a signed correlation-clustering objective."""
    adjacency = [{} for _ in range(size)]
    queue = []
    comparable = (components[left] == components[right]) & (margins != 0)
    for a, b, weight in zip(left[comparable].tolist(), right[comparable].tolist(), margins[comparable].tolist(), strict=True):
        adjacency[a][b] = weight
        adjacency[b][a] = weight
        if weight > 0:
            queue.append((-weight, a, b))
    heapify(queue)
    parent = {}
    accepted = 0
    while queue:
        negative, a, b = heappop(queue)
        links_a, links_b = adjacency[a], adjacency[b]
        if links_a.get(b) != -negative:
            continue
        parent[b] = a
        accepted += 1
        links_a.pop(b)
        links_b.pop(a)
        for other, weight in links_b.items():
            adjacency[other].pop(b)
            combined = links_a.get(other, 0.0) + weight
            links_a[other] = combined
            adjacency[other][a] = combined
            if combined > 0:
                heappush(queue, (-combined, min(a, other), max(a, other)))
        links_b.clear()
    return np.asarray([find(parent, q) for q in range(size)]), accepted, int(comparable.sum())


def cluster_report(labels, ids, assignments):
    groups = dict(zip(ids, assignments, strict=True))
    sizes = Counter(assignments.tolist())
    return {"clusters": len(sizes), "largest": max(sizes.values()), "multi_member": sum(n > 1 for n in sizes.values()),
            "test": classification(labels, lambda pair: bool(groups[pair[0]] == groups[pair[1]]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postlinks", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/fundamental-50000"))
    parser.add_argument("--ranking", choices=("bm25", "vector", "hybrid"), default="bm25")
    parser.add_argument("--training-exclusion-ids", type=Path, help="Exclude the groups of every ID in this manifest")
    args = parser.parse_args()
    output = args.output
    start = time.monotonic()
    fixed = sample(output / "sample.parquet")
    ids = np.asarray([row["question_id"] for row in fixed])
    labels = load_labels("evaluation/pilot_labels.csv")
    dev = [label for label in labels if label.split == "dev"]
    test = [label for label in labels if label.split == "test"]
    source = Path("so_questions_mysql.parquet")
    links = pq.read_table(args.postlinks, columns=["PostId", "RelatedPostId", "LinkTypeId"])
    exclusion_ids = (np.loadtxt(args.training_exclusion_ids, dtype=np.int64) if args.training_exclusion_ids else ids)
    assert np.isin(ids, exclusion_ids).all()
    train, external, provenance = community_pairs(links, source, exclusion_ids.tolist(), labels)
    current_ids = set(ids.tolist())
    external = [label for label in external if label.left in current_ids and label.right in current_ids]
    provenance["external_test_positive_pairs"] = len(external)
    print(f"Prepared training groups: {provenance}", flush=True)
    train_ids = {q for pairs in train.values() for pair in pairs for q in pair}
    training_posts = load_training_posts(source, train_ids)
    if not (output / "training-embeddings.npy").exists():
        training_vectors = encode(training_posts, Path("models/all-MiniLM-L6-v2"))
        np.save(output / "training-embeddings.npy", training_vectors)
        np.save(output / "training-ids.npy", np.asarray([row["question_id"] for row in training_posts]))
    else:
        assert np.array_equal(np.load(output / "training-ids.npy"), [row["question_id"] for row in training_posts])
        training_vectors = np.load(output / "training-embeddings.npy")
    embeddings = np.concatenate((np.load(output / "embeddings.npy"), training_vectors))
    print("Calculating pair features", flush=True)
    features = PairFeatures(fixed + training_posts, embeddings)
    lookup = {row["question_id"]: i for i, row in enumerate(fixed + training_posts)}

    def pair_indices(pairs):
        indices = np.asarray([(lookup[a], lookup[b]) for a, b in pairs], dtype=np.int64)
        return indices[:, 0], indices[:, 1]

    train_x = features.calculate(*pair_indices(train[0] + train[1]))
    train_y = np.repeat([0, 1], len(train[0]))
    learner = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
    learner.fit(train_x, train_y)
    ranking = np.load(output / ("dense.npy" if args.ranking == "vector" else f"{args.ranking}.npy"))
    candidates, left, right = unique_edges(ranking)
    all_label_left, all_label_right = pair_indices([label.pair for label in labels])
    label_in_candidates = np.isin(all_label_left * len(ids) + all_label_right, candidates, assume_unique=True)
    label_supervised, label_lexical = predict_scores(features, learner, all_label_left, all_label_right)
    dev_index = np.asarray([label.split == "dev" for label in labels])
    pair_results = {}
    for name, values in (("supervised", label_supervised), ("lexical", label_lexical)):
        tuned, meets = cutoff(dev, values[dev_index], label_in_candidates[dev_index])
        decisions = dict(zip((label.pair for label in test),
                             (values[~dev_index] >= tuned["threshold"]) & label_in_candidates[~dev_index], strict=True))
        pair_results[name] = {"dev": tuned, "dev_precision_target_met": meets,
                              "test": classification(test, lambda pair: bool(decisions[pair]))}

    print(f"Scoring {len(candidates):,} undirected {args.ranking} candidates", flush=True)
    supervised, lexical = predict_scores(features, learner, left, right)
    print("Scoring finished. Comparing the two clustering objectives.", flush=True)
    def log_odds(values):
        clipped = np.clip(values, 1e-5, 1 - 1e-5)
        return np.log(clipped / (1 - clipped))

    assignments = {}
    cluster_results = {}
    for scorer, values in (("supervised", supervised), ("lexical", lexical)):
        tau = pair_results[scorer]["dev"]["threshold"]
        positive = values >= tau
        components = threshold_components(len(ids), left, right, positive)
        margins = log_odds(values.astype(np.float64)) - log_odds(tau)
        margins[positive & (margins <= 0)] = 1e-10
        signed, merges, usable_edges = signed_clustering(len(ids), left, right, margins, components)
        cluster_results[scorer] = {
            "positive_edges": int(positive.sum()), "signed_edges_within_positive_components": usable_edges,
            "signed_contractions": merges,
            "connected_components": cluster_report(test, ids, components), "signed": cluster_report(test, ids, signed),
        }
        assignments[scorer] = (components, signed)
    components, signed = assignments["supervised"]
    report = {
        "training": provenance, "candidate_method": args.ranking, "candidate_pairs": len(candidates), "pair_scoring": pair_results,
        **cluster_results["supervised"], "cluster_by_scorer": cluster_results,
        "seconds": time.monotonic() - start,
    }
    if external:
        report["extra_community_positive_retrieval"] = {
            name: recall_report(ids, np.load(output / file), external)
            for name, file in (("bm25", "bm25.npy"), ("vector", "dense.npy"), ("hybrid", "hybrid.npy"))
        }
        report["extra_community_positive_clustering"] = {
            name: cluster_report(external, ids, assignments)["test"]["recall"]
            for name, assignments in (("connected_components", components), ("signed", signed))
        }
    write_json(output / f"dedup-{args.ranking}.json", report)
    np.savez_compressed(output / f"memberships-{args.ranking}.npz", question_ids=ids,
                        connected_components=components, signed=signed,
                        lexical_connected_components=assignments["lexical"][0], lexical_signed=assignments["lexical"][1])
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
