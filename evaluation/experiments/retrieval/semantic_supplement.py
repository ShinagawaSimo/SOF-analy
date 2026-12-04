"""Append exact MiniLM neighbors to a saved BM25 candidate graph."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from so_dedup.pipeline.search import ranking_metrics
from so_dedup.clustering.complete_link import unique_edges
from so_dedup.metrics import Label, load_labels, write_json


def supplemental_neighbors(candidates, embeddings, quota, *, batch_size=128):
    """Rank unseen neighbors by cosine, using question offsets to break ties."""
    if quota < 0 or batch_size < 1:
        raise ValueError("The quota must be nonnegative and the batch size must be positive.")
    embeddings = np.asarray(embeddings, dtype=np.float32, order="C")
    if embeddings.ndim != 2 or not embeddings.shape[1]:
        raise ValueError("Embeddings must have one nonempty vector per question.")
    size = len(embeddings)
    if (candidates.ndim != 2 or candidates.shape[0] != size
            or not np.issubdtype(candidates.dtype, np.integer)
            or np.any((candidates < -1) | (candidates >= size))):
        raise ValueError("BM25 candidates contain invalid question offsets.")

    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("Embeddings must have finite, nonzero norms.")
    unit_embeddings = embeddings / norms[:, None]
    result = np.full((size, quota), -1, dtype=np.int32)
    take = min(quota, max(0, size - 1))
    if not take:
        return result

    for first in range(0, size, batch_size):
        available = candidates[first:first + batch_size]
        scores = unit_embeddings[first:first + len(available)] @ unit_embeddings.T
        rows = np.arange(len(scores))
        offsets = first + rows
        scores[rows, offsets] = -np.inf
        excluded = np.where(available >= 0, available, offsets[:, None])
        scores[rows[:, None], excluded] = -np.inf
        selected = np.argpartition(scores, size - take, axis=1)[:, -take:]

        for row, (weights, hits) in enumerate(zip(scores, selected, strict=True)):
            boundary = weights[hits].min()
            higher = hits[weights[hits] > boundary]
            if np.isfinite(boundary):
                tied = np.flatnonzero(weights == boundary)[:take - len(higher)]
                higher = np.concatenate((higher, tied))
            ordered = higher[np.lexsort((higher, -weights[higher]))]
            result[first + row, :len(ordered)] = ordered
    return result


def run(build_directory, assets, labels_path, community_path, output, quota):
    build = json.loads((build_directory / "build.json").read_text(encoding="utf-8"))
    tables = build_directory / build["table_root"]
    with np.load(tables / "bm25-candidates.npz") as saved:
        ids, candidates = saved["ids"], saved["candidates"]
    if not np.array_equal(ids, np.load(assets / "ids.npy")):
        raise ValueError("The saved candidate and embedding question IDs must match in order.")
    embeddings = np.load(assets / "embeddings.npy")
    provenance = json.loads((assets / "provenance.json").read_text(encoding="utf-8"))
    labels = load_labels(labels_path)
    community = [Label(int(left), int(right), True, "test", "postlinks", "")
                 for left, right in json.loads(community_path.read_text(encoding="utf-8"))]
    known_ids = set(ids.tolist())
    if any(identifier not in known_ids for label in [*labels, *community] for identifier in label.pair):
        raise ValueError("Every labeled question must occur in the saved build.")

    start = perf_counter()
    semantic = supplemental_neighbors(candidates, embeddings, quota)
    seconds = perf_counter() - start
    combined = np.concatenate((candidates, semantic), axis=1)
    suites = {
        "development": [label for label in labels if label.split == "dev"],
        "pilot_test": [label for label in labels if label.split == "test"],
        "community": community,
    }
    report = {
        "questions": len(ids),
        "manifest_sha256": build["manifest_sha256"],
        "embedding_provenance": provenance,
        "semantic_quota": quota,
        "retrieval_seconds": seconds,
        "directed_candidates_added": int(np.count_nonzero(semantic >= 0)),
        "undirected_candidates": {"bm25": len(unique_edges(candidates)[0]),
                                  "supplemented": len(unique_edges(combined)[0])},
        "metrics": {
            name: {"bm25": ranking_metrics(ids, candidates, pairs),
                   "supplemented": ranking_metrics(ids, combined, pairs)}
            for name, pairs in suites.items()
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        archive = Path(directory) / "semantic-candidates.npz"
        np.savez(archive, ids=ids, candidates=combined, semantic_candidates=semantic)
        archive.replace(output / archive.name)
    write_json(output / "semantic-supplement.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("outputs/bm25-50000-clean"))
    parser.add_argument("--assets", type=Path, default=Path("outputs/bm25-fusion-assets"))
    parser.add_argument("--labels", type=Path, default=Path("evaluation/pilot_labels.csv"))
    parser.add_argument("--community-pairs", type=Path, default=Path("outputs/bm25-data/community.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/bm25-next"))
    parser.add_argument("--quota", type=int, default=10)
    args = parser.parse_args()
    report = run(args.build, args.assets, args.labels, args.community_pairs, args.output_dir, args.quota)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
