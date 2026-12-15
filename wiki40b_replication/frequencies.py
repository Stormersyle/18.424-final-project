"""Count reconstructed wordforms with the released UnigramLM boundary convention."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd


SPECIAL = ("<unk>", "<s>", "</s>", "<pad>")
test_types = None


def words(line):
    return (piece.replace(" ", "") for piece in line.rstrip("\n").removeprefix("▁").split(" ▁"))


def count_file(path):
    with path.open(encoding="utf-8") as handle:
        if test_types is None:
            return Counter(
                word for line in handle for word in words(line)
                if word and not any(marker in word for marker in SPECIAL)
            )
        return Counter(word for line in handle for word in words(line) if word in test_types)


def main():
    global test_types
    source = Path("unigram")
    parts = source / "parts"
    print("Counting reconstructed test words.", flush=True)
    test = count_file(source / "test.txt")
    test_types = set(test)
    print(f"Test vocabulary has {len(test):,} types. Counting train and validation frequencies.", flush=True)
    columns = {}
    for split in ("validation", "train"):
        counts = Counter()
        shards = sorted(parts.glob(f"{split}-*.txt"))
        if len(shards) != (19 if split == "train" else 2):
            raise ValueError(f"Missing encoded shards for {split}")
        # The RunPod Linux multiprocessing context shares the test vocabulary via fork.
        with ProcessPoolExecutor(max_workers=10) as pool:
            for shard, partial in zip(shards, pool.map(count_file, shards), strict=True):
                counts.update(partial)
                print(f"Counted {shard.name}", flush=True)
        columns[f"{split}_count"] = pd.Series(counts, dtype="int64")
    table = pd.DataFrame({"test_count": pd.Series(test, dtype="int64")}).join(pd.DataFrame(columns))
    table = table.fillna(0).astype("int64").rename_axis("word").reset_index()
    target = Path("results")
    target.mkdir(exist_ok=True)
    table.to_parquet(target / "word_frequencies.parquet", index=False)


if __name__ == "__main__":
    main()
