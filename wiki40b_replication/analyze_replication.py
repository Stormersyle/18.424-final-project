"""Evaluate the published English comparison and the new lexical outcomes."""

import json
from pathlib import Path
import re

import cmudict
from homoglyphs import Languages
import numpy as np
import pandas as pd

from evaluation import PREDICTORS, evaluation_rows, objectives


ALPHABET = frozenset(Languages.get_alphabet(["en"]))
OUTCOMES = ("letters", "phonemes", "figure_ms", "figure_and_buckeye_ms")
CONFIG = {"seed": 7, "bootstrap_replicates": 199}


def pronounce(words, figure, supplement):
    dictionary = cmudict.dict()
    inventory = {phone for phone, _ in cmudict.phones()}
    fallback = None
    rows = []
    for word in words:
        entries = dictionary.get(word.lower(), [])
        if entries:
            sequence = entries[0]
            source = "CMUDict"
        else:
            if fallback is None:
                from g2p_en import G2p
                fallback = G2p()
            sequence = fallback(word)
            source = "g2p-en"
        phones = [re.sub("[012]$", "", phone) for phone in sequence]
        if not phones or any(phone not in inventory for phone in phones):
            phones = []
            source = "unresolved"
        missing = sorted(set(phones) - figure.keys())
        unresolved = sorted(set(phones) - figure.keys() - supplement.keys())
        rows.append(dict(
            word=word, pronunciation=" ".join(phones), pronunciation_source=source, cmudict_variants=len(entries),
            phonemes=len(phones) if phones else None,
            figure_ms=sum(figure[p] for p in phones) if phones and not missing else None,
            figure_and_buckeye_ms=sum(figure.get(p, supplement.get(p)) for p in phones) if phones and not unresolved else None,
            phones_missing_from_figure=" ".join(missing), phones_missing_from_both=" ".join(unresolved),
        ))
    return pd.DataFrame(rows)


def attach_frequencies(moment_file, frequencies):
    scores = pd.read_parquet(moment_file)
    observed = scores.merge(frequencies, on="word", validate="1:1")
    observed = observed[np.isfinite(observed.mu) & np.isfinite(observed.m) & observed.mu.gt(0)].copy()
    smoothed = observed.train_count + 1
    observed["zipf_full"] = -np.log2(smoothed / smoothed.sum())
    return observed


def evaluate(model, vocabulary, subset, outcomes):
    derived, audit = objectives(subset, r=1)
    # The prior project normalizes Zipf over each evaluation sample. The released
    # comparison normalizes before the alphabet filter and frequency cutoff.
    derived.rename(columns={"A_zipf": "A_zipf_within_sample_bits", "q_train": "q_train_within_sample"}, inplace=True)
    derived["A_zipf"] = derived.zipf_full
    derived["q_train_global"] = np.exp2(-derived.zipf_full)
    audit = {key.replace("A_", "A_within_sample_", 1) if key.startswith("A_") else key: value
             for key, value in audit.items()}
    audit["A_global_code_probability_mass_on_subset"] = derived.q_train_global.sum()
    audit["A_global_code_mean_under_test_p_bits"] = derived.p_w @ derived.A_zipf
    ids = dict(lm_id=model, vocabulary=vocabulary)
    results = []
    for outcome in outcomes:
        rows, _, _, _ = evaluation_rows(derived.dropna(subset=[outcome]), outcome, ids, CONFIG)
        results.extend(rows)
    return derived.assign(**ids), results, dict(ids, **audit)


def language_model_diagnostics(results):
    raw_path = Path("raw_manifest.json")
    if not raw_path.is_file():
        return []
    raw = json.loads(raw_path.read_text())["test"]
    rows = []
    for name in ("transformer", "ngram"):
        stats = json.loads((results / f"{name}_test.json").read_text())
        bits = stats["model_surprisal_bits"] / stats["model_tokens"]
        rows.append(dict(
            **stats, bits_per_model_token=bits, model_token_perplexity=2**bits,
            bits_per_raw_character=stats["model_surprisal_bits"] / (raw["characters"] + raw["articles"]),
        ))
    pd.DataFrame(rows).to_csv(results / "language_model_diagnostics.csv", index=False)
    return rows


def verify_original_metrics(predictions, metrics):
    """Cross-check the original regression convention using its library APIs."""
    from scipy.stats import pearsonr, spearmanr
    from sklearn.linear_model import LinearRegression

    ids = metrics.loc[metrics.vocabulary.eq("original_top25000")].set_index("predictor")
    for name in ("zipf", "piantadosi", "pimentel"):
        x = predictions[PREDICTORS[name]].to_numpy()
        y = predictions.letters.to_numpy()
        weights = predictions.n_w.to_numpy()
        fit = LinearRegression(fit_intercept=False).fit(x[:, None], y, sample_weight=weights)
        legacy_root = np.sqrt(np.average((y - fit.predict(x[:, None])) ** 2, weights=weights))
        expected = [legacy_root, spearmanr(x, y).statistic, pearsonr(x, y).statistic]
        np.testing.assert_allclose(ids.loc[name, ["legacy_root_wmse", "spearman", "pearson"]].astype(float),
                                   expected, atol=1e-10, rtol=1e-10)
    print("Verified the three original predictors against SciPy correlations and the released regression convention.")


def render(destination, metrics, coverage, diagnostics):
    lines = [
        "# Pimentel et al. English Wiki40B replication", "",
        "The original comparison uses alphabetic English types ranked by training frequency, capped at",
        "25,000. The new analyses add RMS surprisal and full-variance UID and evaluate the new outcomes",
        "on vocabulary matched across the transformer and word 3-gram. The duration measured from the",
        "figure uses only complete pronunciations. A separate sensitivity analysis backfills unavailable",
        "phone durations with the earlier Buckeye training-speaker means.", "",
        "| Vocabulary | LM | Outcome | Predictor | Types | Spearman | Pearson | WMSE | Legacy root-WMSE |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in metrics.itertuples():
        lines.append(f"| {row.vocabulary} | {row.lm_id} | {row.outcome} | {row.predictor} | "
                     f"{row.n_types:,} | {row.spearman:.4f} | {row.pearson:.4f} | {row.wmse:.4f} | {row.legacy_root_wmse:.4f} |")
    lines += ["", "## Pronunciation coverage", ""]
    for field, count in coverage.items():
        lines.append(f"- {field.replace('_', ' ')} · {count:,}")
    if diagnostics:
        lines += [
            "", "## Held-out language-model diagnostics", "",
            "| Model | Scored lexical words | Model tokens | Bits per raw character |",
            "|---|---:|---:|---:|",
        ]
        for row in diagnostics:
            lines.append(f"| {row['model']} | {row['word_tokens']:,} | {row['model_tokens']:,} | "
                         f"{row['bits_per_raw_character']:.4f} |")
        lines.append("")
        lines.append("Bits per raw character use the released definition, including line endings in the denominator.")
    lines += [
        "", "## Replication details", "",
        "- The 2023 paper specifies UnigramLM, while its released wrapper defaults to BPE. This run follows the",
        "  paper for segmentation and uses the pinned Fairseq fork and released training settings.",
        "- The pinned Hugging Face English Wiki40B split is in a Parquet representation of the Google dataset.",
        "  The paper used TensorFlow Datasets. The Hugging Face shard order was retained. The authors’ original",
        "  tokenizer, article order, and transformer checkpoint were unavailable for byte-level comparison.",
        "- The published paper gives English Spearman correlations of approximately 0.09 for Zipf and 0.21 for",
        "  mean contextual surprisal under UnigramLM. The original comparison above can be compared with those values.",
        "- Orthographic character counts use the original case-sensitive vocabulary. Pronunciation lookup uses",
        "  lowercased CMUDict forms and the first listed pronunciation, with g2p-en for absent forms.",
        "- Legacy root-WMSE is the square root of the weighted error, as computed in the reference analysis script.",
        "  The WMSE column preserves squared units.", "",
        "[Paper](https://aclanthology.org/2023.emnlp-main.137/) · [Wiki40B](https://huggingface.co/datasets/google/wiki40b) · "
        "[Training code](https://github.com/tpimentelms/fairseq-lm-train-and-eval)", "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")


def main():
    results = Path("results")
    frequencies = pd.read_parquet(results / "word_frequencies.parquet")
    transformer = attach_frequencies(results / "transformer_test.parquet", frequencies)
    english = transformer.loc[transformer.word.map(lambda word: set(word) <= ALPHABET)]
    # Stable sorting makes the policy for exact frequency ties explicit.
    selected = english.sort_values(["train_count", "word"], ascending=[False, True]).head(25000).copy()
    selected["letters"] = selected.word.str.len()
    fig = pd.read_csv("figure_phone_durations.csv").set_index("phoneme").mean_ms.to_dict()
    phone_means = pd.read_csv("buckeye_train_phone_means.csv").query("n_included >= 10")
    supplement = phone_means.set_index(phone_means.phone.str.upper()).mean_ms.to_dict()
    pd.DataFrame([
        dict(phoneme=phone, mean_ms=fig.get(phone, supplement.get(phone)),
             source="supplied_figure" if phone in fig else "buckeye_training_speakers" if phone in supplement else "missing")
        for phone, _ in cmudict.phones()
    ]).to_csv(results / "phone_duration_sources.csv", index=False)
    lengths = pronounce(selected.word, fig, supplement)
    selected = selected.merge(lengths, on="word", validate="1:1")
    lengths.to_csv(results / "pronunciations.csv", index=False)
    cover = dict(
        original_ranked_types=len(selected), english_alphabetic_types=len(english),
        with_phoneme_count=int(selected.phonemes.notna().sum()),
        figure_only_duration=int(selected.figure_ms.notna().sum()),
        figure_plus_buckeye_duration=int(selected.figure_and_buckeye_ms.notna().sum()),
    )
    combined_metrics, combined_predictors, audits = [], [], []

    def store(model, name, frame, outcomes):
        predictors, metrics, audit = evaluate(model, name, frame, outcomes)
        combined_predictors.append(predictors)
        combined_metrics.extend(metrics)
        audits.append(audit)

    store("fairseq_unigramlm", "original_top25000", selected, ("letters",))
    ngram = pd.read_parquet(results / "ngram_test.parquet")
    common = selected.merge(ngram[["word", "n_w", "mu", "m", "n_oov"]], on="word", suffixes=("", "_ngram"), validate="1:1")
    # Type support and observed frequency weights come from the same transformer test word stream.
    cover["matched_across_language_models"] = len(common)
    for outcome in OUTCOMES:
        valid = common.dropna(subset=[outcome])
        if len(valid) < 5:
            continue
        name = f"matched_{outcome}"
        store("fairseq_unigramlm", name, valid, (outcome,))
        store("kenlm_3gram_mkn", name, valid.assign(mu=valid.mu_ngram, m=valid.m_ngram), (outcome,))
    metrics = pd.DataFrame(combined_metrics)
    metrics["legacy_root_wmse"] = np.sqrt(metrics.wmse)
    verify_original_metrics(combined_predictors[0], metrics)
    metrics.to_csv(results / "metrics.csv", index=False)
    pd.concat(combined_predictors, ignore_index=True).to_parquet(results / "word_predictors.parquet", index=False)
    pd.DataFrame(audits).to_csv(results / "objectives.csv", index=False)
    (results / "coverage.json").write_text(json.dumps(cover, indent=2) + "\n")
    render(results / "REPORT.md", metrics, cover, language_model_diagnostics(results))


if __name__ == "__main__":
    main()
