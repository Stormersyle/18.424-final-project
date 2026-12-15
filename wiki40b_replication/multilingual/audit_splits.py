"""Check the pinned Parquet split counts and disjointness of article IDs."""

import json
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq
import yaml

from download import LANGUAGES, REPO, REVISION


def main():
    with urlopen(f"{REPO}/resolve/{REVISION}/README.md", timeout=45) as page:
        metadata = yaml.safe_load(page.read().decode().split("---", 2)[1])
    catalog = {row["config_name"]: row for row in metadata["dataset_info"]}
    base = Path("huggingface") / REVISION
    audit = {}
    for language in LANGUAGES:
        ids, records = {}, {}
        sizes = {}
        for split in catalog[language]["splits"]:
            name = split["name"]
            expected = split["num_examples"]
            total = 0
            unique, versions = set(), set()
            for shard in sorted((base / language).glob(f"{name}-*.parquet")):
                for batch in pq.ParquetFile(shard).iter_batches(batch_size=8192, columns=["wikidata_id", "version_id"]):
                    values = batch.column(0).to_pylist()
                    total += len(values)
                    unique.update(values)
                    versions.update(zip(values, batch.column(1).to_pylist(), strict=True))
            if total != expected:
                raise ValueError(f"Unexpected article count for {language}/{name}: {total=}, {expected=}")
            ids[name] = unique
            records[name] = versions
            sizes[name] = total
        pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
        intersections = {f"{left}_{right}": len(ids[left] & ids[right]) for left, right in pairs}
        exact = {f"{left}_{right}": len(records[left] & records[right]) for left, right in pairs}
        audit[language] = dict(
            articles=sizes, duplicate_ids={name: total-len(ids[name]) for name, total in sizes.items()},
            article_id_overlap=intersections, article_id_version_overlap=exact,
        )
        print(f"{language}: {sizes}. ID overlaps {intersections}; ID/version overlaps {exact}.", flush=True)
    (Path("manifests") / "split_audit.json").write_text(json.dumps(dict(revision=REVISION, languages=audit), indent=2) + "\n")


if __name__ == "__main__":
    main()
