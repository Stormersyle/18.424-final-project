"""Export normalized Wiki40B documents and count train frequencies for test types."""

import argparse
import codecs
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as parquet

from download import LANGUAGES, REVISION
from prepare import concatenate, normalize_article


test_types = None


def export_shard(args):
    source, parts = args
    target = parts / f"{source.stem}.txt"
    temporary = target.with_suffix(".part")
    docs = encoded = tokens = chars = 0
    with temporary.open("w", encoding="utf-8") as output:
        for batch in parquet.ParquetFile(source).iter_batches(batch_size=512, columns=["text"]):
            for text in batch.column(0).to_pylist():
                # The pinned export stores most languages as Python bytes reprs.
                if text[:2] in {"b'", 'b"'} and text[-1] == text[1]:
                    text = codecs.escape_decode(text[2:-1].encode("ascii"))[0].decode("utf-8")
                    encoded += 1
                if "_START_ARTICLE_" in text and "_START_ARTICLE_\n" not in text:
                    raise ValueError(f"Unresolved article marker encoding in {source}")
                line = normalize_article(text)
                docs += 1
                tokens += line.count(" ") + bool(line)
                chars += len(line)
                output.write(line + "\n")
    temporary.replace(target)
    return docs, encoded, tokens, chars


def export(language, base):
    raw = base / "raw"
    parts = raw / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    source = Path("huggingface") / REVISION / language
    expected = json.loads((Path("manifests") / f"{language}.json").read_text())["files"]
    source_files = sorted(source.glob("*.parquet"))
    if {f.name for f in source_files} != {Path(row["path"]).name for row in expected}:
        raise ValueError(f"Verified shard list differs from files on disk for {language}")
    stats = {}
    for split in ("train", "validation", "test"):
        shards = [p for p in source_files if p.name.startswith(split + "-")]
        with ProcessPoolExecutor(max_workers=4) as pool:
            total = list(pool.map(export_shard, [(shard, parts) for shard in shards]))
        docs, encoded, tokens, chars = (sum(values) for values in zip(*total, strict=True))
        concatenate([parts / f"{shard.stem}.txt" for shard in shards], raw / f"{split}.txt")
        stats[split] = dict(articles=docs, decoded_bytes_repr=encoded, whitespace_tokens=tokens, characters=chars)
        print(f"{language} {split}: {docs:,} documents, {encoded:,} decoded byte strings, {tokens:,} whitespace tokens", flush=True)
    (base / "raw_stats.json").write_text(json.dumps(stats, indent=2) + "\n")


def count_shard(path):
    with path.open(encoding="utf-8") as f:
        return Counter(word for line in f for word in line.split() if word in test_types)


def collect_counts(base):
    global test_types
    result = base / "results"
    scored = pd.read_parquet(result / "ngram_test.parquet", columns=["word"])
    test_types = set(scored.word)
    counts = Counter()
    paths = sorted((base / "raw" / "parts").glob("train-*.txt"))
    if not paths:
        raise FileNotFoundError("No normalized training shards")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for path, counted in zip(paths, pool.map(count_shard, paths), strict=True):
            counts.update(counted)
            print(f"Counted raw training frequencies from {path.name}", flush=True)
    frame = pd.DataFrame({"word": scored.word, "train_count": scored.word.map(counts).fillna(0).astype("int64")})
    target = result / "word_frequencies.parquet"
    temporary = target.with_suffix(".part")
    frame.to_parquet(temporary, index=False)
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=LANGUAGES)
    parser.add_argument("--frequencies", action="store_true")
    args = parser.parse_args()
    base = Path("runs") / args.language
    if args.frequencies:
        collect_counts(base)
    else:
        export(args.language, base)


if __name__ == "__main__":
    main()
