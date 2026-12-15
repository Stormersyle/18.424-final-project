"""Convert pinned Wiki40B Parquet, then fit and apply a SentencePiece tokenizer."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import shutil

import pyarrow.parquet as parquet
import sentencepiece as spm


REVISION = "06bfe584d8193cf58f79c6354ecc2a2b94a7deea"
SPLITS = {"train": 2_926_536, "validation": 163_597, "test": 162_274}
ARTICLE_MARKERS = re.compile(r"(_START_ARTICLE_\n[^_]*|_START_PARAGRAPH_\n|_START_SECTION_\n[^_]*)")


def normalize_article(text):
    # Mirror wiki-tokenizer's document mode with --dont-tokenize.
    cleaned = ARTICLE_MARKERS.sub("\n", text.replace("_NEWLINE_", " "))
    return " ".join(" ".join(cleaned.splitlines()).split())


def raw_shard(pair):
    source, destination = pair
    target = destination / (source.stem + ".txt")
    temporary = target.with_suffix(".txt.part")
    rows = words = characters = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for batch in parquet.ParquetFile(source).iter_batches(batch_size=512, columns=["text"]):
            for text in batch.column(0).to_pylist():
                normalized = normalize_article(text)
                rows += 1
                words += normalized.count(" ") + bool(normalized)
                characters += len(normalized)
                handle.write(normalized + "\n")
    temporary.replace(target)
    return rows, words, characters


def concatenate(paths, target):
    part = target.with_suffix(".txt.part")
    with part.open("wb") as f:
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, f, 2**22)
    part.replace(target)


def export_raw(root, workers):
    downloaded = root / "huggingface" / REVISION / "en"
    raw = root / "raw"
    parts = raw / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    totals = {}
    for split, expected_rows in SPLITS.items():
        sources = sorted(downloaded.glob(f"{split}-*.parquet"))
        expected_shards = 19 if split == "train" else 2
        if len(sources) != expected_shards:
            raise ValueError(f"Incomplete {split} download: {len(sources)} shards")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(raw_shard, [(source, parts) for source in sources]))
        rows, tokens, chars = (sum(numbers) for numbers in zip(*results, strict=True))
        if rows != expected_rows:
            raise ValueError(f"Unexpected Wiki40B {split} article count: {rows:,}")
        concatenate([parts / (source.stem + ".txt") for source in sources], raw / f"{split}.txt")
        totals[split] = dict(articles=rows, whitespace_tokens=tokens, characters=chars)
        print(f"Wiki40B {split}: {rows:,} articles, {tokens:,} whitespace tokens", flush=True)
    (root / "raw_manifest.json").write_text(json.dumps(totals, indent=2) + "\n")


def encoded_shard(args):
    source, destination, model_path = args
    tokenizer = spm.SentencePieceProcessor(model_file=str(model_path))
    temporary = destination / (source.name + ".part")
    pieces = 0
    with source.open(encoding="utf-8") as reader, temporary.open("w", encoding="utf-8") as writer:
        batch = []
        for line in reader:
            batch.append(line.strip())
            if len(batch) == 64:
                for token_line in tokenizer.encode(batch, out_type=str, num_threads=1):
                    writer.write(" ".join(token_line) + "\n")
                    pieces += len(token_line)
                batch = []
        for token_line in tokenizer.encode(batch, out_type=str, num_threads=1):
            writer.write(" ".join(token_line) + "\n")
            pieces += len(token_line)
    temporary.replace(destination / source.name)
    return pieces


def tokenize(root, workers, tokenizer_type):
    raw = root / "raw"
    target = root / tokenizer_type
    parts = target / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    model = target / "spm.model"
    if not model.is_file():
        spm.SentencePieceTrainer.train(
            input=str(raw / "train.txt"), model_prefix=str(target / "spm"),
            model_type=tokenizer_type, vocab_size=32000, character_coverage=1.0,
            train_extremely_large_corpus=True,
        )
    counts = {}
    for split in SPLITS:
        sources = sorted((raw / "parts").glob(f"{split}-*.txt"))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            counts[split] = sum(pool.map(encoded_shard, [(source, parts, model) for source in sources]))
        concatenate([parts / source.name for source in sources], target / f"{split}.txt")
        print(f"{split}: {counts[split]:,} {tokenizer_type} pieces (before EOS)", flush=True)
    (target / "token_counts.json").write_text(json.dumps(counts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["raw", "tokenize"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--tokenizer", choices=["unigram", "bpe"], default="unigram")
    args = parser.parse_args()
    if args.stage == "raw":
        export_raw(args.root, args.workers)
    else:
        tokenize(args.root, args.workers, args.tokenizer)


if __name__ == "__main__":
    main()
