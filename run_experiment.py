"""Run the Buckeye word-length experiment and write reproducible outputs."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import yaml

from buckeye_data import duration_stats, phone_mapping, read_corpus, split_speakers, word_lengths
from evaluation import PREDICTORS, PRIMARY_OUTCOMES, adjust_bh, analyze, speaker_bootstrap
from language_models import score_occurrences


def manifest(config, recordings):
    packages = ["numpy", "pandas", "scipy", "pyarrow", "matplotlib", "cmudict", "transformers",
                "PyYAML", "torch", "huggingface-hub", "tokenizers", "safetensors"]
    reference = Path("reference/pimentel")
    return dict(
        config=config, python=platform.python_version(), os=platform.platform(),
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        packages={package: version(package) for package in packages},
        model_revision=config["revision"], tokenizer_revision=config["revision"],
        reference_commit=subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"],
                                                 text=True).strip() if reference.exists() else None,
        corpus_recordings=len(recordings), corpus_speakers=int(recordings.speaker.nunique()),
    )


def save_json(value, target):
    target.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_figures(primary, training_phones, results_dir, config):
    folder = results_dir / "figures"
    folder.mkdir(exist_ok=True)
    threshold = config["min_test_counts"][0]
    metrics = primary["metrics"].query("uid_scope == 'matched' and filter == 'alphabet' and min_test_count == @threshold")
    metrics = metrics.loc[metrics.type_cap.ne("top10000")]
    sizes = {"letters": "Letters", "phonemes": "Phonemes", "duration_sum_ms": "Duration proxy (ms)",
             "actual_duration_ms": "Actual duration (ms)"}
    rows = primary["word_predictors"]
    baseline = rows.loc[rows.lm_id.eq("distilgpt2") & rows.vocabulary.isin(
        metrics.loc[metrics.lm_id.eq("distilgpt2") & metrics.type_cap.ne("top10000"), "vocabulary"]
    )].drop_duplicates("word")

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(len(sizes), len(PREDICTORS), figsize=(16, 11), layout="constrained")
    for i, (outcome, ylabel) in enumerate(sizes.items()):
        clean = baseline.dropna(subset=[outcome])
        for j, (name, field) in enumerate(PREDICTORS.items()):
            ax = axes[i, j]
            ax.scatter(clean[field], clean[outcome], s=8, alpha=.35, color="#215a86")
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(name)
    fig.suptitle("DistilGPT2 predictors on matched Buckeye word types")
    save(fig, "predictor_scatter")

    for score in ("spearman", "pearson", "wmse", "heldout_wmse"):
        fig, axes = plt.subplots(len(sizes), 4, figsize=(15, 11), layout="constrained")
        for i, (outcome, label) in enumerate(sizes.items()):
            for j, lm in enumerate(["2gram", "3gram", "4gram", "distilgpt2"]):
                ax = axes[i, j]
                values = metrics.loc[metrics.outcome.eq(outcome) & metrics.lm_id.eq(lm)].drop_duplicates("predictor")
                if values.empty:
                    continue
                arr = values.set_index("predictor").reindex(PREDICTORS)
                positions = np.arange(len(arr))
                ax.scatter(arr[score], positions, color="#215a86", zorder=3)
                ax.hlines(positions, arr[score + "_lo"], arr[score + "_hi"], color="#457b9d")
                ax.set_yticks(positions, arr.index if j == 0 else [])
                if j == 0:
                    ax.set_ylabel(label)
                if i == 0:
                    ax.set_title(lm)
                ax.grid(axis="x", alpha=.2)
        fig.suptitle(f"{score.replace('_', ' ').upper()} and paired type-bootstrap intervals")
        save(fig, f"ranking_{score}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    plausible = training_phones.duration_ms.dropna()
    axes[0].hist(plausible.clip(upper=500), bins=65, alpha=.5, label="All training intervals")
    axes[0].hist(training_phones.loc[training_phones.qc.eq("included"), "duration_ms"], bins=60,
                 histtype="step", label="Included training intervals")
    axes[0].set(xlabel="Segment duration (ms; raw plot capped at 500)", ylabel="Intervals")
    axes[0].legend(fontsize=8)
    word_durations = baseline.actual_duration_ms.dropna()
    axes[1].hist(word_durations, bins=40, color="#215a86")
    axes[1].set(xlabel="Mean actual test word duration (ms)", ylabel="Matched types")
    save(fig, "duration_qc")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    bins = pd.cut(baseline.n_w, [0, 2, 5, 10, 20, 50, 100, np.inf])
    for name, field in PREDICTORS.items():
        effects = []
        for _, part in baseline.groupby(bins, observed=True):
            estimate = spearmanr(part[field], part.letters).statistic if min(part[field].nunique(), part.letters.nunique()) > 1 else np.nan
            effects.append(estimate)
        ax.plot(bins.cat.categories[bins.cat.categories.isin(bins.dropna().unique())].astype(str),
                effects, marker="o", label=name)
    ax.set(xlabel="Held-out token count per type", ylabel="Spearman with letters")
    ax.legend(fontsize=8)
    save(fig, "frequency_bins")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    test = primary["metrics"].query("lm_id == 'distilgpt2' and outcome == 'letters' and uid_scope == 'matched'")
    for ax, kind in zip(axes, ["alphabet", "no_punctuation", "all_lexical"]):
        for name, group in test.loc[test["filter"].eq(kind) & test.type_cap.ne("top10000")].groupby("predictor"):
            group = group.sort_values("min_test_count")
            ax.plot(group.min_test_count, group.spearman, marker="o", label=name)
        ax.set(xlabel="Minimum held-out count", title=kind.replace("_", " "))
    axes[0].set_ylabel("Spearman with letters")
    axes[-1].legend(fontsize=8)
    save(fig, "threshold_sensitivity")


def report(root, tables, diagnostics, assignments, elapsed, config):
    threshold = config["min_test_counts"][0]
    main = tables["metrics"].query(
        "split_index == 0 and filter == 'alphabet' and uid_scope == 'matched' and min_test_count == @threshold"
    )
    main = main[main.outcome.isin(PRIMARY_OUTCOMES) & main.type_cap.ne("top10000")].drop_duplicates(
        ["lm_id", "outcome", "predictor"]
    )
    environment = json.loads((root / "results" / "environment.json").read_text(encoding="utf-8"))
    primary_types = int(main.n_types.max())
    lines = [
        "# Buckeye word-length experiment", "",
        f"Completed on RunPod in {elapsed / 60:.1f} minutes with {environment['corpus_speakers']} speakers "
        f"and {environment['corpus_recordings']} recordings. The primary split uses seed {config['seed']}.",
        f"The table uses the {threshold}-occurrence minimum and the matched alphabetic vocabulary ranked by training frequency.",
        f"The primary matched vocabulary has {primary_types:,} types. "
        + ("The 10,000- and 25,000-type cutoffs exceed its size." if primary_types < 10_000 else ""),
        "WMSE is in squared units of its outcome. The main confidence intervals use paired type resampling",
        "with fixed predictors. Separate speaker-cluster intervals recompute the test frequencies, moments,",
        "and UID lengths. Speaker partition sensitivity is in the alternate split directories.", "",
        "| LM | Outcome | Types | Tokens | Highest Spearman | Lowest WMSE |",
        "|---|---|---:|---:|---|---|",
    ]
    for (lm, outcome), part in main.groupby(["lm_id", "outcome"]):
        strongest = part.loc[part.spearman.idxmax()]
        lowest = part.loc[part.wmse.idxmin()]
        lines.append(
            f"| {lm} | {outcome} | {int(lowest.n_types):,} | {int(lowest.n_tokens):,} | "
            f"{strongest.predictor} ({strongest.spearman:.3f}) | {lowest.predictor} ({lowest.wmse:.3f}) |"
        )
    letter_rows = main.loc[main.lm_id.eq("distilgpt2") & main.outcome.eq("letters")].set_index("predictor")
    clustered_path = root / "results" / "speaker_cluster_pairwise.csv"
    if clustered_path.exists() and "zipf" in letter_rows.index:
        clustered = pd.read_csv(clustered_path)
        cluster_letters = clustered.loc[clustered.lm_id.eq("distilgpt2") & clustered.outcome.eq("letters")]
        frequent = letter_rows.loc["zipf"]
        conditional = letter_rows.drop("zipf").wmse.idxmin()
        conditional_row = letter_rows.loc[conditional]
        pair = cluster_letters.loc[cluster_letters["first"].eq("zipf") & cluster_letters["second"].eq(conditional)]
        if len(pair) == 1:
            bounds = pair.iloc[0]
            lines += [
                "", f"For DistilGPT2 and letter count on {int(frequent.n_types):,} matched types "
                f"({int(frequent.n_tokens):,} tokens), the lowest-WMSE contextual predictor was {conditional}. "
                f"The Zipf-minus-{conditional} difference was {frequent.wmse - conditional_row.wmse:.3f} letter² "
                f"(95% speaker-cluster interval {bounds.wmse_lo:.3f} to {bounds.wmse_hi:.3f}). "
                f"With held-out-type calibration, the two WMSE values were {frequent.heldout_wmse:.3f} "
                f"and {conditional_row.heldout_wmse:.3f} letter², respectively.",
            ]
    lines += ["", "## Language-model diagnostics", "",
              "| LM | Scored words | Coverage | Mean bits/word | Word perplexity |",
              "|---|---:|---:|---:|---:|"]
    for lm, values in diagnostics[0].iterrows():
        lines.append(f"| {lm} | {int(values.n_scored):,} | {values.coverage:.2%} | "
                     f"{values.mean_bits:.3f} | {values.perplexity:.2f} |")
    lines += [
        "", "## Interpretation", "",
        "- B and F give identical relative lengths. D shares the relative lengths of C. G, H, and I share the",
        "  RMS-surprisal relative lengths, so their correlations and re-fitted WMSE coincide algebraically.",
        "  Random-capacity objectives in the CSV are recorded as the coefficient of mean capacity squared,",
        "  with the same additive E[R²] term left symbolic.",
        "- The aggregate-rate analyses use a reference rate of 1 in the applicable length units. The normalized",
        "  predictions do not estimate an empirical information rate. Symbol weighting represents signal-time",
        "  weighting for the duration proxy.",
        "- The Piantadosi comparison uses train-only smoothed word n-grams, following the paper’s held-out BNC",
        "  analysis. Rare train words and unseen test words are scored via a shared unknown event. See OOV fractions",
        "  before comparing n-gram cross-entropies with GPT-2.",
        "- Pimentel trained a 6-layer, 512-hidden-size transformer on Wiki40B with UnigramLM tokenization. This",
        "  adaptation uses pretrained DistilGPT2 with 768 hidden units. OpenWebText overlap with Buckeye is unknown.",
        "  Summed byte-BPE losses form an operational word score which depends on tokenization and word boundaries.",
        "- Buckeye records conversational speech with pauses, fillers, and repairs. Punctuation in native",
        "  alignments is sparse. Context uses recording and available transcript line boundaries, intervening",
        "  annotation markers, and an explicit pause rule. Some sentence boundaries remain uncertain.",
        "- Phone duration estimates pool matched surface segments from training speakers. The duration sum is",
        "  a canonical lexical proxy. Actual test word duration is a separate, secondary outcome.",
        "- The length-stratified held-out-type WMSE and the partial correlations are supplementary analyses.",
        "  Pairwise table intervals are pointwise. BH-adjusted p-values for standalone and partial associations",
        "  are supplied across each analysis output family.",
        "- The full-word marginal transformer, alternate pretraining models, and asymmetry sensitivity were",
        "  outside this run. The robustness rows use alternate speaker partitions, frequency thresholds,",
        "  text filters, LM orders, and a trimmed-phone-duration outcome.",
        "- Speaker-cluster resampling holds the training LM and length lexicon fixed, with only six held-out",
        "  speakers in the primary split. Each replicate uses the observed members of the original matched",
        "  vocabulary and recomputes evaluation weights and the vocabulary-coupled UID optimum.",
        "", "## Reproduction", "", "`python run_experiment.py`", "",
    ]
    for index, assignment in assignments.items():
        counts = pd.Series(assignment).value_counts()
        lines.append(f"- Split {index} includes {counts['train']} training, {counts['validation']} validation, and {counts['test']} test speakers.")
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    corpus = args.corpus or Path(config["corpus"])
    root = args.output
    started = time.monotonic()
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    for folder in (root / "results", root / "data"):
        folder.mkdir(parents=True, exist_ok=True)
    words, phones, recordings = read_corpus(corpus, config["gap_seconds"])
    speakers = set(words.speaker)
    if len(speakers) != config["expected_speakers"]:
        raise ValueError(f"Expected {config['expected_speakers']} speakers but found {len(speakers)}.")
    if words.token_id.duplicated().any() or (words.word_duration_ms.dropna() <= 0).any():
        raise ValueError("Invalid token identities or durations.")
    print(f"Parsed {len(words):,} word-tier rows, {len(phones):,} phone-tier rows, {len(recordings)} recordings.")
    save_json(manifest(config, recordings), root / "results" / "environment.json")
    split_indices = [0] if args.primary_only or args.prepare_only else [0, *config["alternate_split_indices"]]
    all_tables, diagnostics, assignments = {}, {}, {}
    for split_index in split_indices:
        run_dir = root if split_index == 0 else root / "robustness" / f"split_{split_index}"
        data_dir, results_dir = run_dir / "data", run_dir / "results"
        for folder in (data_dir, results_dir):
            folder.mkdir(parents=True, exist_ok=True)
        assignment = split_speakers(speakers, config["seed"], split_index)
        assignments[split_index] = assignment
        for table in (words, phones):
            table["split"] = table.speaker.map(assignment)
        save_json(assignment, results_dir / "speaker_split.json")
        recordings.assign(split=recordings.speaker.map(assignment)).to_csv(results_dir / "recording_audit.csv", index=False)
        words.to_parquet(data_dir / "occurrences_preprocessed.parquet", index=False)
        words.groupby(["split", "exclusion"]).size().rename("n").to_csv(results_dir / "exclusions.csv")
        lexical = words.loc[words.segment.notna()].copy()
        if lexical.groupby("segment")[["speaker", "recording", "split"]].nunique().gt(1).any().any():
            raise ValueError("An utterance crosses a speaker, recording, or dataset split.")
        if lexical.groupby("segment").end_s.diff().dropna().le(0).any():
            raise ValueError("An utterance has non-increasing end timestamps.")
        lexical.groupby(["split", "speaker"]).word.agg(["size", "nunique"]).to_csv(results_dir / "lexical_counts.csv")
        mapping = phone_mapping()
        phone_stats, qc_phones = duration_stats(phones, config)
        lengths = word_lengths(lexical, phone_stats, mapping, config)
        raw_labels = qc_phones.groupby(["raw_label", "phone", "qc"]).size().rename("n_intervals")
        raw_labels.to_csv(results_dir / "phone_label_qc.csv")
        qc_phones.loc[qc_phones.qc.eq("included")].groupby(["phone", "speaker"]).duration_ms.agg(
            ["size", "mean", "median"]
        ).to_csv(results_dir / "phone_speaker_qc.csv")
        qc_phones.to_parquet(data_dir / "training_phone_intervals.parquet", index=False)
        phone_stats.to_csv(data_dir / "phone_duration_means.csv", index=False)
        mapping.to_csv(data_dir / "canonical_to_buckeye_phones.csv", index=False)
        lengths.to_csv(data_dir / "word_lengths.csv", index=False)
        print(f"Split {split_index}: {len(lexical):,} lexical tokens. Length estimates saved.")
        if args.prepare_only:
            return
        scored, lm_diag, discounts = score_occurrences(lexical, config)
        diagnostics[split_index] = lm_diag
        scored = scored.merge(lexical[["token_id", "start_s", "end_s", "interview", "pos"]], on="token_id", validate="m:1")
        scored.to_parquet(data_dir / "occurrences_scored.parquet", index=False)
        lm_diag.to_csv(results_dir / "lm_diagnostics.csv")
        save_json(discounts, results_dir / "ngram_configuration.json")
        print(f"Split {split_index}: saved {len(scored):,} scored LM-occurrence rows.")
        tables = analyze(scored, lexical, lengths, config, split_index)
        for key, cols in [("metrics", ["spearman_p", "pearson_p"]), ("partial_correlations", ["p_value"])]:
            for col in cols:
                if col in tables[key]:
                    tables[key][col + "_bh"] = adjust_bh(tables[key][col])
        for key, table in tables.items():
            dest = data_dir if key == "word_predictors" else results_dir
            table.to_csv(dest / f"{key}.csv", index=False)
        all_tables[split_index] = tables
        if split_index == 0:
            clustered, replicates = speaker_bootstrap(scored, tables, config)
            clustered.to_csv(results_dir / "speaker_cluster_pairwise.csv", index=False)
            replicates.to_csv(results_dir / "speaker_cluster_replicates.csv", index=False)
            make_figures(tables, qc_phones, results_dir, config)
            report(root, tables, diagnostics, assignments, time.monotonic()-started, config)
        print(f"Split {split_index}: analysis and outputs complete.")
    for key in ("metrics", "partial_correlations", "pairwise", "reliability", "coverage"):
        pd.concat([tables[key] for tables in all_tables.values()], ignore_index=True).to_csv(
            root / "results" / f"{key}_all_splits.csv", index=False,
        )
    report(root, all_tables[0], diagnostics, assignments, time.monotonic()-started, config)


if __name__ == "__main__":
    main()
