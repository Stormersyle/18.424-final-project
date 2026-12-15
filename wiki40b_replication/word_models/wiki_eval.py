"""Compare the two n-grams and the two causal word2vec models on Wiki40B."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from compare import compare
from durations import wiki_lengths
from paths import LANGUAGES, WORK, directory


MODELS = ("bigram", "trigram", "cbow", "skipgram")
OUTCOMES = ("letters", "phonemes", "duration_ms")
LENGTH_VERSION = "2"


def fit_lengths(language, root):
    destination = root / "lengths.csv"
    marker = root / "lengths.version"
    if marker.exists() and marker.read_text() == LENGTH_VERSION and destination.exists():
        return
    lengths = wiki_lengths(language, root)
    lengths["letters"] = lengths.word.str.len()
    missing = lengths.duration_ms.isna().sum()
    partial = destination.with_suffix(".part")
    lengths.to_csv(partial, index=False)
    partial.replace(destination)
    marker.write_text(LENGTH_VERSION)
    print(f"{language}: {len(lengths):,} length rows, {missing:,} unavailable duration sums.", flush=True)


def heldout_moments(root, language, model):
    if model == "trigram":
        path = directory(language) / "results" / "ngram_test.parquet"
    elif model == "bigram":
        path = root / "bigram_test.parquet"
    else:
        path = root / f"{model}.parquet"
    return pd.read_parquet(path, columns=["word", "mu", "m", "n_w"] + (
        ["target_oov"] if model in {"cbow", "skipgram"} else []
    )).set_index("word")


def evaluate(language):
    root = WORK / "wiki" / language
    result = root / "results"
    complete = result / "complete"
    if complete.exists() and complete.read_text() == LENGTH_VERSION:
        return
    words = pd.read_csv(root / "lengths.csv", keep_default_na=False, na_values={"phonemes": [""], "duration_ms": [""]})
    frequencies = pd.read_csv(root / "candidate_counts.tsv", sep="\t", keep_default_na=False)
    data = words.merge(frequencies, on="word", validate="1:1")
    denominator = json.loads((root / "encoding.json").read_text())["zipf_denominator"]
    data["zipf_full"] = -np.log2((data.train_count + 1) / denominator)
    coverage = dict(language=language, candidate_types=len(data))
    count = heldout_moments(root, language, "trigram").n_w
    data = data.join(count.rename("n_w"), on="word", how="inner", validate="1:1")
    known_by_both = set(data.word)
    for model in MODELS:
        scores = heldout_moments(root, language, model).reindex(data.word)
        if not np.array_equal(scores.n_w.to_numpy(), data.n_w.to_numpy()):
            raise ValueError(f"Test token counts differ for {language}/{model}")
        data = data.join(scores[["mu", "m"]].add_prefix(model+"_"), on="word", validate="1:1")
        if "target_oov" in scores:
            coverage[model+"_oov_types"] = int(scores.target_oov.sum())
            known_by_both &= set(scores.loc[~scores.target_oov].index)
    rows = []
    for scope, sample in [("original", data), ("known_neural_target", data.loc[data.word.isin(known_by_both)])]:
        metadata = dict(corpus="Wiki40B", language=language, split_index=0, scope=scope)
        rows.append(compare(sample, {name: (name+"_mu", name+"_m") for name in MODELS}, OUTCOMES,
                            metadata, seed=7, destination=result/scope))
    metrics = pd.concat(rows, ignore_index=True)
    metrics.to_csv(result / "metrics.csv", index=False)
    coverage.update(common_types=len(data), known_types=len(known_by_both),
                    phoneme_types=int(data.phonemes.notna().sum()), duration_types=int(data.duration_ms.notna().sum()))
    (result / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    complete.write_text(LENGTH_VERSION)
    print(coverage, flush=True)


def run_pending(mode):
    pending = list(LANGUAGES)
    with ThreadPoolExecutor(max_workers=4 if mode == "duration" else 2) as pool:
        jobs = {}
        while pending or jobs:
            for language in list(pending):
                root = WORK / "wiki" / language
                ready = (root / "encoded.ok").exists()
                if mode == "analysis":
                    version = root / "lengths.version"
                    ready &= ((root / "neural.ok").exists() and (root / "bigram_test.json").exists()
                              and version.exists() and version.read_text() == LENGTH_VERSION)
                if ready:
                    jobs[language] = pool.submit(fit_lengths, language, root) if mode == "duration" else pool.submit(evaluate, language)
                    pending.remove(language)
            for language, job in list(jobs.items()):
                if job.done():
                    job.result()
                    del jobs[language]
            if pending or jobs:
                time.sleep(15)
    (WORK / "logs" / f"wiki-{mode}.ok").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["duration", "analysis"])
    args = parser.parse_args()
    run_pending(args.mode)
