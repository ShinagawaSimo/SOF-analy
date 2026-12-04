"""Read local result tables, evaluate reviewed labels, and run the semantic probe."""

import json
import time
from pathlib import Path

import pyarrow.parquet as pq

from ..metrics import classification, recall_at_k, write_json
from ..text import tokens


def rows(output, table, columns=None, filters=None):
    return pq.read_table(Path(output) / table, columns=columns, filters=filters).to_pylist()


def query(output, question_id):
    output = Path(output)
    metadata = json.loads((output / "build.json").read_text(encoding="utf-8"))
    bm25 = metadata.get("method") == "bm25"
    tables = output / metadata["table_root"] if bm25 else output
    current = rows(tables, "questions", filters=[("question_id", "=", question_id)])
    if not current:
        selection = "Add it to the --sample-ids manifest" if bm25 else "Pass --include-id when building"
        raise ValueError(f"Question {question_id} is not in this build. {selection}.")
    hits = rows(tables, "retrieval", filters=[("question_id", "=", question_id)])
    hits.sort(key=lambda item: item["rank"])
    membership = None
    cluster = []
    if metadata["status"] != "retrieval_only":
        membership, = rows(tables, "clusters", filters=[("question_id", "=", question_id)])
        cluster = rows(tables, "clusters", filters=[("cluster_id", "=", membership["cluster_id"])])
    if bm25 and hits:
        from ..retrieval.ranking import matched_snippet

        posts = rows(tables, "questions", ["question_id", "title", "body_html", "tags"],
                     [("question_id", "in", [hit["neighbor_id"] for hit in hits])])
        by_id = {post["question_id"]: post for post in posts}
        for hit in hits:
            hit["matched_snippet"] = matched_snippet(current[0], by_id[hit["neighbor_id"]])
    related = {item["neighbor_id"] for item in hits} | {item["question_id"] for item in cluster}
    info = {item["question_id"]: item for item in rows(
        tables, "questions", ["question_id", "title", "link", "tags"], [("question_id", "in", sorted(related))]
    )}
    return {
        "status": metadata["status"],
        "question": {"question_id": question_id, "title": current[0]["title"], "link": current[0]["link"]},
        "top10": [{**item, **{key: info[item["neighbor_id"]][key] for key in ("title", "link", "tags")}} for item in hits],
        "cluster": membership,
        "representative": info[membership["representative_id"]] if membership else None,
        "members": [info[item["question_id"]] for item in sorted(cluster, key=lambda row: row["question_id"])],
    }


def neighbors(output, table, query_ids):
    by_query = {}
    for item in sorted(
        rows(output, table, ["question_id", "neighbor_id", "rank"], [("question_id", "in", sorted(query_ids))]),
        key=lambda item: item["rank"],
    ):
        by_query.setdefault(item["question_id"], []).append(item["neighbor_id"])
    return by_query


def semantic_experiment(output, labels, model_dir, limit):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    start = time.monotonic()
    required = {key for label in labels for key in label.pair}
    corpus = rows(output, "questions", ["question_id", "title", "body"])
    corpus = sorted(corpus, key=lambda item: (item["question_id"] not in required, item["question_id"]))
    corpus = corpus[:max(limit, len(required))]
    ids = np.asarray([item["question_id"] for item in corpus], dtype=np.int64)
    tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(Path(model_dir) / "model.onnx"), options, providers=["CPUExecutionProvider"])
    input_names = {item.name for item in session.get_inputs()}
    vectors = []
    for offset in range(0, len(corpus), 32):
        batch = corpus[offset:offset + 32]
        encodings = tokenizer.encode_batch([(item["title"], item["body"][:1600]) for item in batch])
        inputs = {
            "input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encodings], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in encodings], dtype=np.int64),
        }
        hidden = session.run(None, {name: inputs[name] for name in input_names})[0]
        mask = inputs["attention_mask"][..., None]
        pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
        vectors.append((pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)).astype(np.float32))
    embeddings = np.concatenate(vectors)
    embedding_seconds = round(time.monotonic() - start, 3)
    start = time.monotonic()
    semantic = {}
    for index, question in enumerate(ids):
        if question in required:
            similarity = embeddings @ embeddings[index]
            similarity[index] = -np.inf
            semantic[int(question)] = ids[np.lexsort((ids, -similarity))[:min(10, len(ids) - 1)]].tolist()
    semantic_lookup_seconds = round(time.monotonic() - start, 3)
    start = time.monotonic()
    allowed = set(ids.tolist())
    # Use all preselected lexical pairs to rank again inside the same corpus.
    pair_rows = rows(output, "directed_candidates", filters=[
        ("question_id", "in", sorted(required)), ("neighbor_id", "in", sorted(allowed))
    ])
    lexical_scores = {}
    for pair in pair_rows:
        if pair["score"] is not None:
            lexical_scores.setdefault(pair["question_id"], []).append((pair["neighbor_id"], pair["score"]))
    lexical = {question: [item[0] for item in sorted(pairs, key=lambda item: (-item[1], item[0]))[:10]]
               for question, pairs in lexical_scores.items()}
    lexical_lookup_seconds = round(time.monotonic() - start, 3)

    def hit(label, rankings):
        return label.right in rankings.get(label.left, []) or label.left in rankings.get(label.right, [])

    added = [label for label in labels if hit(label, semantic) and not hit(label, lexical)]
    terms = {item["question_id"]: set(tokens(item["title"])) for item in corpus}
    low_overlap = []
    for label in labels:
        left, right = (terms[question] for question in label.pair)
        overlap = len(left & right) / max(len(left | right), 1)
        if label.duplicate and overlap <= 0.30:
            low_overlap.append(label)
    return {
        "model": "all-MiniLM-L6-v2", "corpus_questions": len(corpus),
        "embedding_seconds": embedding_seconds, "semantic_lookup_seconds": semantic_lookup_seconds,
        "lexical_table_lookup_seconds": lexical_lookup_seconds,
        "lexical_recall_at_10": recall_at_k(labels, lexical),
        "semantic_recall_at_10": recall_at_k(labels, semantic),
        "low_title_overlap": {
            "max_token_jaccard": 0.30, "known_positive_pairs": len(low_overlap),
            "lexical_recall_at_10": recall_at_k(low_overlap, lexical),
            "semantic_recall_at_10": recall_at_k(low_overlap, semantic),
        },
        "newly_retrieved_known_duplicates": [label.pair for label in added if label.duplicate],
        "newly_retrieved_known_negatives": [label.pair for label in added if not label.duplicate],
    }


def evaluate(output, labels, model_dir=None, semantic_size=1000):
    output = Path(output)
    metadata = json.loads((output / "build.json").read_text(encoding="utf-8"))
    test = [label for label in labels if label.split == "test"]
    if not test:
        raise ValueError("Evaluation requires a held-out test split.")
    ids = sorted({question for label in test for question in label.pair})
    clusters = {item["question_id"]: item["cluster_id"] for item in rows(
        output, "clusters", ["question_id", "cluster_id"], [("question_id", "in", ids)]
    )}
    if missing := set(ids) - clusters.keys():
        raise ValueError(f"Held-out IDs not in this build: {sorted(missing)[:10]}. Rebuild with --labels.")
    pairs = {label.pair for label in test}
    candidates = {
        (item["left_id"], item["right_id"]): item for item in rows(output, "candidates", filters=[
            ("left_id", "in", ids), ("right_id", "in", ids)
        ]) if (item["left_id"], item["right_id"]) in pairs
    }
    positive = [label for label in test if label.duplicate]
    good_candidates = sum(label.pair in candidates for label in positive)
    threshold = metadata["threshold"]

    def same_cluster(pair):
        return clusters[pair[0]] == clusters[pair[1]]

    def predicted_pair(pair):
        item = candidates.get(pair)
        return bool(item and item["score"] is not None and threshold is not None and item["score"] >= threshold)

    retrieval = neighbors(output, "retrieval", ids)
    baseline = neighbors(output, "baseline", ids)
    missed, false_merges, false_edges, retrieved_negatives = [], [], [], []
    for label in test:
        left, right = label.pair
        retained = right in retrieval.get(left, []) or left in retrieval.get(right, [])
        if label.duplicate and not same_cluster(label.pair):
            stage = ("candidate generation" if label.pair not in candidates else
                     "threshold not calibrated" if threshold is None else
                     "representative verification" if predicted_pair(label.pair) else "pair score")
            missed.append(dict(pair=label.pair, retrieved_in_top_10=retained, stage=stage, note=label.note))
        if not label.duplicate and retained:
            retrieved_negatives.append(dict(pair=label.pair, note=label.note))
        if not label.duplicate and same_cluster(label.pair):
            false_merges.append(dict(pair=label.pair, note=label.note))
        if not label.duplicate and predicted_pair(label.pair):
            false_edges.append(dict(pair=label.pair, note=label.note))
    scorecard = {
        "test_pairs": len(test), "test_positives": len(positive), "status": metadata["status"], "threshold": threshold,
        "known_positive_candidate_recall": good_candidates / len(positive) if positive else None,
        "baseline_title_recall_at_10": recall_at_k(test, baseline),
        "three_field_recall_at_10": recall_at_k(test, retrieval),
        "pair_classification": classification(test, predicted_pair) if threshold is not None else None,
        "cluster_classification": classification(test, same_cluster) if threshold is not None else None,
        "missed_duplicates": missed, "false_merges": false_merges, "false_positive_edges": false_edges,
        "retrieved_known_negative_pairs": retrieved_negatives,
    }
    write_json(output / "evaluation.json", scorecard)
    if model_dir is not None:
        scorecard["semantic"] = semantic_experiment(output, test, model_dir, semantic_size)
        write_json(output / "evaluation.json", scorecard)
    return scorecard
