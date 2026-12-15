"""Repeat the original Buckeye splits with two n-grams and causal word2vec models."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from buckeye_data import duration_stats, phone_mapping, read_corpus, split_speakers, word_lengths
from language_models import KneserNey
from compare import compare
from paths import BUCKEYE, WORK
from shallow_lm import fit_from_files


OUTCOMES = ("letters", "phonemes", "duration_sum_ms")
MODELS = ("bigram", "trigram", "cbow", "skipgram")
SCORE_COLUMNS = {name: [name + "_mu", name + "_m"] for name in MODELS}


def segments(rows, split):
    return [part.word.tolist() for _, part in rows.loc[rows["split"].eq(split)].groupby("segment", sort=False)]


def encode(train, test, terms, root):
    vocabulary = [word for word, _ in Counter(word for segment in train for word in segment).most_common(65534)]
    encoded = {word: i + 2 for i, word in enumerate(vocabulary)}
    requested = {word: i + 1 for i, word in enumerate(terms)}
    root.mkdir(parents=True, exist_ok=True)
    (root / "vocabulary.txt").write_text("\n".join(vocabulary) + "\n", encoding="utf-8")
    (root / "eval_types.txt").write_text("\n".join(terms) + "\n", encoding="utf-8")
    counts = {}
    for name, documents in [("train", train), ("test", test)]:
        ids = [encoded.get(word, 1) if word is not None else 0
               for segment in documents for word in [*segment, None]]
        np.asarray(ids, dtype="<u2").tofile(root / f"{name}.bin")
        counts[f"{name}_tokens"] = len(ids)
    indices = [requested.get(word, 0) for segment in test for word in [*segment, None]]
    np.asarray(indices, dtype="<u2").tofile(root / "test_types.bin")
    (root / "encoding.json").write_text(json.dumps(counts))


def add_baseline(frame, train, test, order, model):
    lm = KneserNey(train, order)
    records = [(word, bits) for sentence in test for word, (bits, _, _) in zip(sentence, lm.score(sentence), strict=True)]
    scores = pd.DataFrame(records, columns=["word", "bits"])
    moments = scores.assign(squared=scores.bits**2).groupby("word").agg(
        mu=("bits", "mean"), m=("squared", "mean"), n_w=("bits", "size"),
    )
    if not (moments.n_w.reindex(frame.word).to_numpy() == frame.n_w).all():
        raise ValueError(f"Wrong test type support for {model}")
    return frame.merge(moments[["mu", "m"]].add_prefix(model + "_"), left_on="word", right_index=True, validate="1:1")


def common_known_targets(root, split_index, seed):
    destination = root / "known_all_targets"
    if (destination / "complete").exists():
        return
    # The original n-grams map training singletons to UNK. The neural vocabulary retains them.
    columns = ["word", "train_count", "n_w", *OUTCOMES, *(c for pair in SCORE_COLUMNS.values() for c in pair)]
    original = pd.read_parquet(root / "original" / "word_predictors.parquet", columns=columns,
                               filters=[("vocabulary", "=", "letters"), ("lm_id", "=", "bigram")])
    known = original.loc[original.train_count.gt(1)]
    metadata = dict(corpus="Buckeye", language="en", split_index=split_index, scope="known_all_targets")
    extra = compare(known, SCORE_COLUMNS, OUTCOMES, metadata, seed=seed, destination=destination)
    coverage = json.loads((root / "coverage.json").read_text())
    coverage.update(all_model_known_types=len(known), all_model_known_tokens=int(known.n_w.sum()))
    (root / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    metrics = pd.read_csv(root / "metrics.csv")
    pd.concat([metrics.loc[metrics.scope.ne("known_all_targets")], extra], ignore_index=True).to_csv(
        root / "metrics.csv", index=False)
    (destination / "complete").touch()
    print(f"Buckeye split {split_index}: {len(known):,} target types known to all four models.", flush=True)


def main():
    config = yaml.safe_load((WORK / "buckeye_config.yaml").read_text())
    corpus = BUCKEYE / "corpus"
    results = BUCKEYE / "results"
    split_indices = (0, *config["alternate_split_indices"])
    if all((results / f"split_{i}" / "complete").exists() for i in split_indices):
        finish(results, split_indices, config["seed"])
        return
    words, phones, recordings = read_corpus(corpus, config["gap_seconds"])
    speakers = set(words.speaker)
    if len(speakers) != 40 or len(recordings) != 255 or len(words) != 354936:
        raise ValueError("Uploaded Buckeye annotations differ from the original run")
    for split_index in split_indices:
        root = results / f"split_{split_index}"
        if (root / "complete").exists():
            continue
        assignments = split_speakers(speakers, config["seed"], split_index)
        words["split"] = words.speaker.map(assignments)
        phones["split"] = phones.speaker.map(assignments)
        lexical = words.loc[words.segment.notna()]
        train, test = segments(lexical, "train"), segments(lexical, "test")
        stats, _ = duration_stats(phones, config)
        lengths = word_lengths(lexical, stats, phone_mapping(), config)
        train_count = Counter(word for sentence in train for word in sentence)
        test_count = Counter(word for sentence in test for word in sentence)
        observed = lengths.loc[lengths.word.str.fullmatch("[a-z]+")].dropna(subset=list(OUTCOMES)).copy()
        observed["train_count"] = observed.word.map(train_count.get).fillna(0).astype(int)
        observed["n_w"] = observed.word.map(test_count.get).fillna(0).astype(int)
        observed = observed.loc[observed.n_w.ge(2)].sort_values(["train_count", "word"], ascending=[False, True]).head(25000)
        if split_index == 0 and (len(observed) != 1664 or observed.n_w.sum() != 35863):
            raise ValueError("Primary vocabulary does not match the original Buckeye run.")
        encode(train, test, observed.word.tolist(), root)
        fit_from_files(root, epochs=10, batch_size=2048, seed=config["seed"])
        observed = add_baseline(observed, train, test, 2, "bigram")
        observed = add_baseline(observed, train, test, 3, "trigram")
        coverage = dict(original_types=len(observed), original_tokens=int(observed.n_w.sum()))
        known_by_both = set(observed.word)
        for model in ("cbow", "skipgram"):
            table = pd.read_parquet(root / f"{model}.parquet")
            if not observed.set_index("word").n_w.sort_index().equals(table.set_index("word").n_w.sort_index()):
                raise ValueError(f"Evaluation counts differ for {model}")
            coverage[f"{model}_oov_types"] = int(table.target_oov.sum())
            known_by_both &= set(table.loc[~table.target_oov, "word"])
            observed = observed.merge(table.set_index("word")[["mu", "m"]].add_prefix(model + "_"),
                                      left_on="word", right_index=True, validate="1:1")
        known = observed.loc[observed.word.isin(known_by_both)]
        coverage["common_types"] = len(known)
        coverage["common_tokens"] = int(known.n_w.sum())
        results_by_scope = []
        for scope, sample in [("original", observed), ("known_neural_target", known)]:
            metadata = dict(corpus="Buckeye", language="en", split_index=split_index, scope=scope)
            results_by_scope.append(compare(sample, SCORE_COLUMNS, OUTCOMES, metadata,
                                            seed=config["seed"], destination=root / scope))
        pd.concat(results_by_scope, ignore_index=True).to_csv(root / "metrics.csv", index=False)
        (root / "coverage.json").write_text(json.dumps(dict(coverage, speakers=assignments), indent=2) + "\n")
        (root / "complete").touch()
        print(f"Buckeye split {split_index}: {coverage}", flush=True)

    finish(results, split_indices, config["seed"])


def finish(results, split_indices, seed):
    for index in split_indices:
        common_known_targets(results / f"split_{index}", index, seed)
    table = pd.concat([pd.read_csv(results / f"split_{i}" / "metrics.csv") for i in split_indices])
    table.to_csv(results / "metrics.csv", index=False)
    (BUCKEYE / "complete").touch()


if __name__ == "__main__":
    main()
