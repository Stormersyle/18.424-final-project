"""Estimate subset correlations from the saved Buckeye predictor values."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from evaluation import PREDICTORS, PRIMARY_OUTCOMES, weighted_correlation


MAIN_VOCABULARY = "alphabet_min2_all_available"
BROAD_VOCABULARY = "broad_all_scored"
NOUNS = {"NN", "NNS", "NNP", "NNPS"}
ADJECTIVES = {"JJ", "JJR", "JJS"}
VERBS = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}
ADVERBS = {"RB", "RBR", "RBS"}
FUNCTION = {"CC", "DT", "EX", "IN", "MD", "PDT", "POS", "PRP", "PRP$", "RP", "TO", "WDT", "WP", "WP$", "WRB"}
AUXILIARY_AMBIGUOUS = set("be am is are was were been being have has had having do does did done doing".split())
ADVERB_AMBIGUOUS = set("not more most less least very too so just only even also still yet then here there".split())
LABELS = {
    "zipf": "Zipf", "piantadosi": "Piantadosi", "pimentel": "Pimentel", "rms": "RMS", "uid": "Full-variance UID",
    "letters": "Letters", "phonemes": "Canonical phones", "duration_sum_ms": "Canonical duration",
}
METRICS = ("spearman", "pearson")
MIN_ESTIMATE_TYPES = 10


def tag_classes(tag):
    if tag in NOUNS:
        return "noun"
    if tag in ADJECTIVES:
        return "adjective"
    if tag in VERBS:
        return "verb"
    if tag in ADVERBS:
        return "adverb"
    if tag in FUNCTION:
        return "function"
    return "other"


def classify_pos(occurrences):
    train = occurrences.loc[
        occurrences.segment.notna() & occurrences["split"].eq("train") & occurrences.pos.notna(), ["word", "pos"]
    ].copy()
    train = train.loc[train.pos.ne("null")]
    train["class"] = train.pos.map(tag_classes)
    train.loc[train.word.isin(AUXILIARY_AMBIGUOUS), "class"] = "other"
    train.loc[train.word.isin(ADVERB_AMBIGUOUS) & train["class"].eq("adverb"), "class"] = "other"
    counts = train.groupby(["word", "class"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["noun", "adjective", "verb", "adverb", "function", "other"], fill_value=0)
    counts["tagged_train_tokens"] = counts.sum(axis=1)
    counts["content_share"] = counts[["noun", "adjective", "verb", "adverb"]].sum(axis=1) / counts.tagged_train_tokens
    counts["core_content_share"] = counts[["noun", "adjective", "verb"]].sum(axis=1) / counts.tagged_train_tokens
    counts["function_share"] = counts["function"] / counts.tagged_train_tokens
    counts["pos_group"] = np.select(
        [counts.content_share >= 0.8, counts.function_share >= 0.8], ["content", "function"], default="mixed_or_other",
    )
    counts["content_core"] = counts.core_content_share >= 0.8
    return counts[["tagged_train_tokens", "content_share", "core_content_share", "function_share", "pos_group", "content_core"]]


def correlations(x, y):
    spearman = weighted_correlation(rankdata(x, axis=-1), rankdata(y, axis=-1), np.ones_like(y))
    pearson = weighted_correlation(x, y, np.ones_like(y))
    return spearman, pearson


def interval(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)


def subset_rows(frame, outcomes, identifiers, rng, n_boot):
    rows = []
    for outcome in outcomes:
        subset = frame.dropna(subset=[outcome])
        n = len(subset)
        freq = subset.train_count
        counts = dict(
            n_types=n, n_test_tokens=int(subset.n_w.sum()),
            min_train_count=freq.min(), median_train_count=freq.median(), max_train_count=freq.max(),
        )
        draws = rng.integers(n, size=(n_boot, n)) if n >= MIN_ESTIMATE_TYPES else None
        y = subset[outcome].to_numpy(dtype=float)
        for name, column in PREDICTORS.items():
            out = dict(identifiers, outcome=outcome, predictor=name, **counts)
            x = subset[column].to_numpy(dtype=float)
            if draws is None or np.ptp(x) == 0 or np.ptp(y) == 0:
                out.update(dict(status="too_few_types" if draws is None else "constant_input", n_bootstrap=0))
            else:
                out.update(dict(status="estimated", n_bootstrap=n_boot))
                for key, point, distribution in zip(METRICS, correlations(x, y), correlations(x[draws], y[draws]), strict=True):
                    low, high = interval(distribution)
                    out.update({key: float(point), key + "_lo": low, key + "_hi": high})
            rows.append(out)
    return rows


def matched_rows(frame, identifiers, rng, n_draws):
    # Match the number of content and function types in each training-count band.
    eligible = frame.loc[frame.pos_group.isin(["content", "function"]) & frame.train_count.gt(0)].copy()
    eligible["band"] = np.floor(np.log2(eligible.train_count)).astype(int)
    blocks = []
    for band, group in eligible.groupby("band"):
        content = group.index[group.pos_group.eq("content")].to_numpy()
        function = group.index[group.pos_group.eq("function")].to_numpy()
        n = min(len(content), len(function))
        if n:
            blocks.append((band, content, function, n))
    n_matched = sum(n for _, _, _, n in blocks)
    if n_matched < MIN_ESTIMATE_TYPES:
        return []
    draws = {kind: [] for kind in ["content", "function"]}
    for _ in range(n_draws):
        draws["content"].append(np.concatenate([rng.choice(c, n, replace=False) for _, c, _, n in blocks]))
        draws["function"].append(np.concatenate([rng.choice(f, n, replace=False) for _, _, f, n in blocks]))
    rows = []
    for outcome in PRIMARY_OUTCOMES:
        y = frame[outcome].to_numpy(dtype=float)
        for name, column in PREDICTORS.items():
            x = frame[column].to_numpy(dtype=float)
            c, f = (np.asarray(draws[kind]) for kind in ("content", "function"))
            rho_c, r_c = correlations(x[c], y[c])
            rho_f, r_f = correlations(x[f], y[f])
            for metric, content, function in zip(METRICS, [rho_c, r_c], [rho_f, r_f], strict=True):
                for group, values in [("content", content), ("function", function), ("content_minus_function", content-function)]:
                    low, high = interval(values)
                    rows.append(dict(
                        identifiers, outcome=outcome, predictor=name, metric=metric, comparison=group,
                        n_types_per_class=n_matched, n_draws=n_draws, n_train_frequency_bands=len(blocks),
                        median=np.nanmedian(values), draw_lo=low, draw_hi=high,
                    ))
    return rows


def process_split(root, index, n_boot, n_draws):
    split = root if index == 0 else root / "robustness" / f"split_{index}"
    data = split / "data"
    keep = ["word", "lm_id", "vocabulary", "n_w", "train_count", "pronunciation_source",
            *PRIMARY_OUTCOMES, *PREDICTORS.values()]
    # Preserve exact ties in the serialized predictor values for rank statistics.
    predictions = pd.read_csv(data / "word_predictors.csv", usecols=keep, float_precision="round_trip")
    occurrences = pd.read_parquet(data / "occurrences_preprocessed.parquet", columns=["word", "pos", "split", "segment"])
    pos = classify_pos(occurrences)
    results, matches, membership = [], [], []
    for lm, model in predictions.groupby("lm_id", sort=True):
        main = model.loc[model.vocabulary.eq(MAIN_VOCABULARY)].merge(
            pos, left_on="word", right_index=True, how="left", validate="1:1",
        ).sort_values("word").reset_index(drop=True)
        main["pos_group"] = main.pos_group.fillna("untagged_train")
        main["tagged_train_tokens"] = main.tagged_train_tokens.fillna(0).astype(int)
        lower_cut, upper_cut = main.train_count.quantile([.25, .75], interpolation="nearest")
        high = main.train_count.ge(upper_cut)
        low = main.train_count.le(lower_cut)
        if lower_cut >= upper_cut:
            raise ValueError(f"The frequency strata overlap in split {index}.")
        main["frequency_group"] = np.select([low, high], ["lower_frequency", "high_frequency"], default="middle_frequency")
        if lm == "distilgpt2":
            columns = ["word", "train_count", "n_w", "frequency_group", "pos_group", "tagged_train_tokens",
                       "content_share", "core_content_share", "function_share", "pronunciation_source"]
            membership.append(main[columns].assign(split_index=index))
        content = main.pos_group.eq("content")
        function = main.pos_group.eq("function")
        groups = {
            "all_matched": main,
            "lower_frequency": main.loc[low],
            "middle_frequency": main.loc[~low & ~high],
            "high_frequency": main.loc[high],
            "content": main.loc[content],
            "function": main.loc[function],
            "content_core": main.loc[main.content_core.eq(True)],
            "content_train_tagged_5plus": main.loc[content & main.tagged_train_tokens.ge(5)],
            "content_lower_frequency": main.loc[content & low],
            "content_middle_frequency": main.loc[content & ~low & ~high],
            "content_high_frequency": main.loc[content & high],
            "function_lower_frequency": main.loc[function & low],
            "function_middle_frequency": main.loc[function & ~low & ~high],
            "function_high_frequency": main.loc[function & high],
            "native_pronunciation": main.loc[main.pronunciation_source.eq("buckeye")],
            "cmudict_fallback": main.loc[main.pronunciation_source.eq("cmudict")],
        }
        ids = dict(split_index=index, lm_id=lm, frequency_lower_cut=int(lower_cut), frequency_upper_cut=int(upper_cut))
        for i, (name, group) in enumerate(groups.items()):
            rng = np.random.default_rng(np.random.SeedSequence([42, index, i]))
            results.extend(subset_rows(group, PRIMARY_OUTCOMES, dict(
                ids, frozen_vocabulary=MAIN_VOCABULARY, min_test_occurrences=2, subset=name,
            ), rng, n_boot))
        matches.extend(matched_rows(main, ids, np.random.default_rng(np.random.SeedSequence([42, index])), n_draws))
        broad = model.loc[model.vocabulary.eq(BROAD_VOCABULARY) & model.word.str.fullmatch("[a-z]+")].sort_values("word")
        for minimum in (2, 1):
            available = broad.loc[broad.n_w.ge(minimum)]
            native = available.pronunciation_source.eq("buckeye")
            missing = available.pronunciation_source.eq("missing")
            for i, (label, group) in enumerate({
                "all_alphabetic": available,
                "native_pronunciation": available.loc[native],
                "no_native_pronunciation": available.loc[~native],
                "train_seen_no_native": available.loc[~native & available.train_count.gt(0)],
                "cmudict_fallback": available.loc[available.pronunciation_source.eq("cmudict")],
                "any_pronunciation": available.loc[~missing],
                "no_pronunciation": available.loc[missing],
            }.items()):
                rng = np.random.default_rng(np.random.SeedSequence([42, index, minimum, i]))
                results.extend(subset_rows(group, ("letters",), dict(
                    ids, frozen_vocabulary=BROAD_VOCABULARY, min_test_occurrences=minimum, subset=label,
                ), rng, n_boot))
    return pd.DataFrame(results), pd.DataFrame(matches), pd.concat(membership, ignore_index=True)


def report(metrics, matched, membership):
    primary = metrics.query("split_index == 0 and lm_id == 'distilgpt2'")
    regular = primary[primary.frozen_vocabulary.eq(MAIN_VOCABULARY)]
    content = regular[regular.subset.eq("content")]
    census = membership.loc[membership.split_index.eq(0), "pos_group"].value_counts()
    baseline = regular.query("subset == 'all_matched' and outcome == 'letters' and predictor == 'zipf'").iloc[0]
    match = matched.query(
        "split_index == 0 and lm_id == 'distilgpt2' and outcome == 'letters' and metric == 'spearman' "
        "and comparison == 'content'"
    )
    lines = [
        "# Buckeye vocabulary-matching check", "",
        "This analysis subsets the saved predictor values from the original experiment. It uses the same held-out",
        "surprisals, frequency estimates, and UID lengths, with an unweighted type-level correlation on each subset.",
        "The main analysis uses the original alphabetic, pronunciation-matched vocabulary and the two-occurrence",
        "test minimum. The pronunciation-missing analysis uses the separately saved broad predictors so missing",
        "entries can be included. Neither analysis recalculates any predictor within a subset.", "",
        f"The primary outcome-matched sample has **{int(baseline.n_types):,} types**. Training POS tags identify "
        f"**{census.get('content', 0):,} content**, **{census.get('function', 0):,} function**, "
        f"**{census.get('mixed_or_other', 0):,} mixed or other**, and "
        f"**{census.get('untagged_train', 0):,} without a training tag**.", "",
        "## Content words in the primary DistilGPT2 split", "",
        "| Outcome | Predictor | Types | Spearman (95% CI) | Pearson (95% CI) |",
        "|---|---|---:|---:|---:|",
    ]
    for row in content.itertuples():
        lines.append(f"| {LABELS[row.outcome]} | {LABELS[row.predictor]} | {row.n_types:,} | "
                     f"{row.spearman:.3f} ({row.spearman_lo:.3f} to {row.spearman_hi:.3f}) | "
                     f"{row.pearson:.3f} ({row.pearson_lo:.3f} to {row.pearson_hi:.3f}) |")
    lines += [
        "", "## Content-word ranges across all three speaker splits",
        "", "Each range spans the four language models on each split.", "",
        "| Outcome | Zipf Spearman | Zipf Pearson | Contextual Spearman | Contextual Pearson |",
        "|---|---:|---:|---:|---:|",
    ]
    all_content = metrics.loc[metrics.subset.eq("content")]
    for outcome in PRIMARY_OUTCOMES:
        group = all_content.loc[all_content.outcome.eq(outcome)]
        zipf = group.loc[group.predictor.eq("zipf")]
        contextual = group.loc[group.predictor.ne("zipf")]
        spans = [f"{part[metric].min():.3f} to {part[metric].max():.3f}"
                 for part in (zipf, contextual) for metric in METRICS]
        lines.append("| " + LABELS[outcome] + " | " + " | ".join(spans) + " |")
    lines += [
        "", "## Primary DistilGPT2 letter count by subset", "",
        f"The lower-frequency group has at most {int(baseline.frequency_lower_cut)} training tokens. "
        f"The high-frequency group has at least {int(baseline.frequency_upper_cut)}. "
        "Cutoffs are the outer quartiles of training count, with ties included.", "",
        "| Subset | Types | Median training count | Zipf ρ / r | Range across contextual predictors, ρ / r |",
        "|---|---:|---:|---:|---:|",
    ]
    for subset, block in regular.loc[regular.outcome.eq("letters")].groupby("subset", sort=False):
        z = block.loc[block.predictor.eq("zipf")].iloc[0]
        c = block.loc[block.predictor.ne("zipf")]
        estimates = (f"{z.spearman:.3f} / {z.pearson:.3f}" if z.status == "estimated" else "—")
        spread = (f"{c.spearman.min():.3f} to {c.spearman.max():.3f} / "
                  f"{c.pearson.min():.3f} to {c.pearson.max():.3f}" if c.spearman.notna().any() else "—")
        lines.append(f"| {subset.replace('_', ' ')} | {z.n_types:,} | {z.median_train_count:g} | {estimates} | {spread} |")
    lines += ["", "## Frequency-matched content and function types", ""]
    if len(match):
        lines.append(f"Each draw used {int(match.n_types_per_class.iloc[0])} types per class on the primary split. "
                     "The two samples contain equal counts per power-of-two band of training frequency. "
                     "Types are sampled without replacement within each draw. The intervals below describe draw "
                     "variability conditional on these vocabularies.")
        lines += ["", "| Predictor | Content median ρ | Function median ρ | Content minus function, median and 95% draw range |",
                  "|---|---:|---:|---:|"]
        for row in match.itertuples():
            group = matched.loc[
                matched.split_index.eq(0) & matched.lm_id.eq("distilgpt2") & matched.outcome.eq("letters")
                & matched.metric.eq("spearman") & matched.predictor.eq(row.predictor)
            ].set_index("comparison")
            f, delta = group.loc["function"], group.loc["content_minus_function"]
            lines.append(f"| {LABELS[row.predictor]} | {row.median:.3f} | {f['median']:.3f} | "
                         f"{delta['median']:.3f} ({delta.draw_lo:.3f} to {delta.draw_hi:.3f}) |")
    lines += [
        "", "## Pronunciation coverage", "",
        "The table uses the frozen broad-vocabulary predictors and orthographic letter count. Individual contextual",
        "predictors and alternate speaker splits are in the CSV. The one-occurrence rows are descriptive checks.",
        "A type with no native entry may still have an entry in CMUDict. Native coverage is partly a function",
        "of training attestation, so these contrasts do not isolate a causal effect of dictionary coverage.", "",
        "| Min. test count | Subset | Types | Median training count | Zipf ρ / r | Contextual range, ρ / r |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    broad = primary.loc[primary.frozen_vocabulary.eq(BROAD_VOCABULARY)]
    for (minimum, subset), block in broad.groupby(["min_test_occurrences", "subset"], sort=False):
        z = block.loc[block.predictor.eq("zipf")].iloc[0]
        c = block.loc[block.predictor.ne("zipf")]
        median = f"{z.median_train_count:g}" if pd.notna(z.median_train_count) else "—"
        estimate = f"{z.spearman:.3f} / {z.pearson:.3f}" if z.status == "estimated" else "—"
        spread = (f"{c.spearman.min():.3f} to {c.spearman.max():.3f} / "
                  f"{c.pearson.min():.3f} to {c.pearson.max():.3f}" if c.spearman.notna().any() else "—")
        lines.append(f"| {minimum} | {subset.replace('_', ' ')} | {z.n_types:,} | {median} | {estimate} | {spread} |")
    no_native = broad.query("subset == 'no_native_pronunciation' and predictor == 'zipf'")
    if len(no_native) and no_native.max_train_count.eq(0).all():
        lines += ["", "All primary types without a native pronunciation were unseen in training. Their Zipf predictions",
                  "are identical, so the Zipf correlation is undefined in that group."]
    lines += [
        "", "## Classification and uncertainty", "",
        "- Content types have nouns, adjectives, lexical verbs, or adverbs in at least 80% of their tagged training",
        "  occurrences. The stricter content analysis omits adverb tags. Forms of *be*, *have*, and *do* and",
        "  selected ambiguous adverbs are excluded from the content classification. The report also checks content",
        "  types with at least five tagged training occurrences.",
        "- Function types have closed-class tags in at least 80% of their tagged training occurrences. Mixed,",
        "  compound, interjection, other, and untagged occurrences do not qualify a type for either class.",
        "- Intervals in the subset table are percentile intervals from paired type resampling with frozen predictors.",
        f"  Estimates require at least {MIN_ESTIMATE_TYPES} eligible types and variation in both variables.",
        "- Both correlation metrics use each type once. A difference between the pooled and within-class correlations",
        "  can reflect restricted frequency or length ranges and should be interpreted within Buckeye.",
        "", "Run from the existing RunPod workspace with `python vocabulary_matching.py`.", "",
    ]
    return "\n".join(lines)


def verify_baseline(root, metrics):
    original = pd.read_csv(root / "results" / "metrics_all_splits.csv", float_precision="round_trip")
    actual = metrics.loc[metrics.subset.eq("all_matched")].rename(columns={"n_test_tokens": "n_tokens"})
    expected = original.loc[
        original.vocabulary.eq(MAIN_VOCABULARY) & original.uid_scope.eq("matched")
        & original.outcome.isin(PRIMARY_OUTCOMES)
    ]
    keys = ["split_index", "lm_id", "outcome", "predictor"]
    comparison = actual.merge(expected, on=keys, suffixes=("_subset", "_original"), validate="1:1")
    if not (len(comparison) == len(expected) == len(actual)):
        raise ValueError("Original and new full-vocabulary comparison rows differ.")
    for column in (*METRICS, "n_types", "n_tokens"):
        np.testing.assert_allclose(comparison[column + "_subset"], comparison[column + "_original"], rtol=0, atol=1e-12)
    print(f"Reproduced {len(comparison)} original full-vocabulary comparison rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--bootstrap", type=int, default=499)
    parser.add_argument("--matched-draws", type=int, default=499)
    args = parser.parse_args()
    outputs = [process_split(args.root, index, args.bootstrap, args.matched_draws) for index in range(3)]
    metrics, matched, membership = (pd.concat(tables, ignore_index=True) for tables in zip(*outputs, strict=True))
    verify_baseline(args.root, metrics)
    destination = args.root / "results" / "vocabulary_matching"
    destination.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(destination / "subset_correlations.csv", index=False)
    matched.to_csv(destination / "frequency_matched_correlations.csv", index=False)
    membership.to_csv(destination / "vocabulary_membership.csv", index=False)
    (destination / "REPORT.md").write_text(report(metrics, matched, membership), encoding="utf-8")
    print(f"Saved {len(metrics):,} subset rows and {len(matched):,} frequency-matched rows to {destination}")


if __name__ == "__main__":
    main()
