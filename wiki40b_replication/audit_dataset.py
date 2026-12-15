"""Audit pinned English Wiki40B split sizes and article identifiers."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from prepare import REVISION, SPLITS


def audit(root):
    source = root / "huggingface" / REVISION / "en"
    identities = {}
    stats = {}
    for split, expected in SPLITS.items():
        sequence = hashlib.sha256()
        count = 0
        items = set()
        for shard in sorted(source.glob(f"{split}-*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=4096, columns=["wikidata_id", "version_id"]):
                for wiki_id, version in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True):
                    sequence.update(f"{wiki_id}\t{version}\n".encode())
                    items.add(wiki_id)
                    count += 1
        if count != expected:
            raise ValueError(f"Unexpected {split} row count: {count}")
        identities[split] = items
        stats[split] = dict(rows=count, distinct_wikidata_ids=len(items), ordered_id_version_sha256=sequence.hexdigest())
    overlap = {}
    for first, second in (("train", "test"), ("train", "validation"), ("validation", "test")):
        overlap[f"{first}_{second}"] = len(identities[first] & identities[second])
    report = dict(revision=REVISION, splits=stats, wikidata_id_overlap=overlap)
    (root / "split_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    audit(Path("."))
