"""Compare BM25, semantic, and hybrid retrieval on a fixed sample."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from so_dedup.retrieval.index import bm25_matrices, text_matrices
from so_dedup.metrics import load_labels, recall_at_k, write_json
from so_dedup.text import visible_body

LIMIT = 100


def sample(path):
    return pq.read_table(path).sort_by("question_id").to_pylist()


def encode(questions, model_dir):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=96, strategy="only_second")
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"])
    input_names = {item.name for item in session.get_inputs()}

    def text_parts(row):
        title = (row["title"] or "")[:260]
        return title, visible_body(row["body_html"])[:500]

    texts = [text_parts(row) for row in questions]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i][0]) + len(texts[i][1]))
    vectors = []
    for start in range(0, len(order), 64):
        batch = tokenizer.encode_batch([texts[i] for i in order[start:start + 64]])
        fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        inputs = {name: np.asarray([getattr(item, fields[name]) for item in batch], dtype=np.int64)
                  for name in input_names}
        mask = inputs["attention_mask"][..., None]
        encoded = session.run(None, inputs)[0]
        pooled = np.sum(encoded * mask, axis=1, dtype=np.float32) / np.maximum(mask.sum(axis=1), 1)
        vectors.append((pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)).astype(np.float32))
        if (start // 64 + 1) % 100 == 0:
            print(f"Encoded {min(start + 64, len(order)):,}/{len(order):,} questions", flush=True)
    return np.concatenate(vectors)[np.argsort(order)]


def best_neighbors(question_count, score_batch):
    ranked = np.full((question_count, LIMIT), -1, dtype=np.int32)
    for offset in range(0, question_count, 128):
        block = score_batch(offset, offset + 128)
        for i, weights in enumerate(block, offset):
            weights[i] = -np.inf
        selected = np.argpartition(block, -LIMIT, axis=1)[:, -LIMIT:]
        for i, (weights, candidates) in enumerate(zip(block, selected, strict=True), offset):
            minimum = weights[candidates].min()
            common = candidates[weights[candidates] > minimum]
            if minimum > 0:
                tied = np.flatnonzero(weights == minimum)
                candidates = np.concatenate([common, tied[:LIMIT - len(common)]])
            else:
                candidates = common
            candidates = candidates[np.lexsort((candidates, -weights[candidates]))]
            ranked[i, :len(candidates)] = candidates
    return ranked


def reciprocal_rank_fusion(bm25, dense):
    result = np.full_like(bm25, -1)
    for i, (lexical, semantic) in enumerate(zip(bm25, dense, strict=True)):
        scores = {}
        for listing in (lexical, semantic):
            for rank, neighbor in enumerate(listing, 1):
                if neighbor >= 0:
                    scores[neighbor] = scores.get(neighbor, 0.0) + 1.0 / (60 + rank)
        merged = sorted(scores, key=lambda neighbor: (-scores[neighbor], neighbor))[:LIMIT]
        result[i, :len(merged)] = merged
    return result


def recall_report(ids, ranking, labels, old_missing=()):
    offsets = {int(identifier): position for position, identifier in enumerate(ids)}
    positives = [label for label in labels if label.duplicate]
    known_questions = {identifier for label in positives for identifier in label.pair}
    neighbors = {identifier: ids[ranking[offsets[identifier]][ranking[offsets[identifier]] >= 0]].tolist()
                 for identifier in known_questions}
    retrieved = [label.pair for label in positives
                 if label.right in neighbors[label.left] or label.left in neighbors[label.right]]
    return {
        "positives": len(positives), "candidates_found": len(retrieved),
        "candidate_recall": len(retrieved) / len(positives),
        "recall_at_10": recall_at_k(labels, neighbors),
        "recovered_min_hash_misses": [pair for pair in retrieved if pair in old_missing],
        "directed_candidate_count": int(np.count_nonzero(ranking >= 0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "bm25", "compare"))
    parser.add_argument("--output", type=Path, default=Path("outputs/fundamental-50000"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/cluster-scale-50000/sample-ids.txt"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/cluster-scale-50000"))
    args = parser.parse_args()
    output = args.output
    questions = sample(output / "sample.parquet")
    ids = np.asarray([row["question_id"] for row in questions], dtype=np.int64)
    expected = np.loadtxt(args.manifest, dtype=np.int64)
    assert np.array_equal(ids, expected) and len(ids) > LIMIT
    start = time.monotonic()
    if args.stage == "encode":
        embeddings = encode(questions, Path("models/all-MiniLM-L6-v2"))
        assert np.isfinite(embeddings).all() and len(embeddings) == len(ids)
        np.save(output / "embeddings.npy", embeddings)
        write_json(output / "embedding.json", {"seconds": time.monotonic() - start, "shape": embeddings.shape})
        return
    if args.stage == "bm25":
        query, index = bm25_matrices(*text_matrices(questions))
        bm25 = best_neighbors(len(ids), lambda lo, hi: (query[lo:hi] @ index).toarray())
        np.save(output / "bm25.npy", bm25)
        write_json(output / "bm25.json", {"seconds": time.monotonic() - start})
        return

    embeddings = np.load(output / "embeddings.npy")
    dense = best_neighbors(len(ids), lambda lo, hi: embeddings[lo:hi] @ embeddings.T)
    search_seconds = time.monotonic() - start
    bm25 = np.load(output / "bm25.npy")
    hybrid = reciprocal_rank_fusion(bm25, dense)
    np.save(output / "dense.npy", dense)
    np.save(output / "hybrid.npy", hybrid)
    labels = [label for label in load_labels("evaluation/pilot_labels.csv") if label.split == "test"]
    old = json.loads((args.baseline / "evaluation.json").read_text())
    missing = {tuple(item["pair"]) for item in old["missed_duplicates"] if item["stage"] == "candidate generation"}
    results = {name: recall_report(ids, ranking, labels, missing)
               for name, ranking in (("bm25", bm25), ("vector", dense), ("hybrid", hybrid))}
    write_json(output / "retrieval.json", {
        "question_count": len(ids), "candidates_per_question": LIMIT, "minhash_old_misses": len(missing),
        "dense_exact_search_seconds": search_seconds, "dense_and_fusion_seconds": time.monotonic() - start,
        "methods": results,
    })
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
