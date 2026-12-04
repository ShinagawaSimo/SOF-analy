"""Regenerate the sorted ID manifest used by the Spark 50,000-question experiment."""

import argparse
from pathlib import Path
from struct import pack

import pyarrow.parquet as pq
from xxhash import xxh64_intdigest

from so_dedup.metrics import load_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seed = 42
    seed_column = pack("<i", seed)

    def spark_hash(identifier):
        first = xxh64_intdigest(pack("<q", identifier), seed=seed)
        second = xxh64_intdigest(seed_column, seed=first)
        return second ^ (1 << 63), identifier  # Signed 64-bit sort order.

    labels = load_labels(args.labels)
    included = {identifier for label in labels for identifier in label.pair}
    ids = {identifier for identifier in pq.read_table(args.questions, columns=["question_id"])[0].to_pylist()
           if identifier and identifier > 0}
    if len(ids) < 50_000 or not included <= ids or len(included) > 50_000:
        parser.error("Need at least 50,000 positive IDs and every labeled question.")
    selected = included.union(sorted(ids - included, key=spark_hash)[:50_000 - len(included)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(("\n".join(map(str, sorted(selected))) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
