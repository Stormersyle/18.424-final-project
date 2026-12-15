"""Publish cross-language tables and a figure from completed Wiki40B jobs."""

import json
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from phonemizer.backend import EspeakBackend

from download import LANGUAGES, REVISION


NAMES = dict(de="German", el="Greek", es="Spanish", et="Estonian", fi="Finnish", he="Hebrew",
             it="Italian", ko="Korean", nl="Dutch", no="Norwegian", ru="Russian", tr="Turkish")
PREDICTORS = dict(zipf="Zipf", piantadosi="Piantadosi", pimentel="Pimentel", rms="RMS", uid="UID")
PUBLISHED_TEST_TOKENS = dict(
    de=32142917, el=2244964, es=21472091, et=999296, fi=2771783, he=1953950,
    it=14500421, ko=1705576, nl=6811235, no=3471183, ru=31624777, tr=3306320,
)


def primary_scores(metrics, outcome):
    vocabulary = "alphabet_top25000" if outcome == "characters" else "matched_phoneme_top25000"
    return metrics.query("outcome == @outcome and vocabulary == @vocabulary")


def table_lines(group):
    lines = [
        "| Language | Types | Zipf | Piantadosi | Pimentel | RMS | UID | Lowest WMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for language, subset in group.groupby("language", sort=False):
        by_predictor = subset.set_index("predictor")
        winner = subset.loc[subset.wmse.idxmin()]
        cells = [f"{by_predictor.loc[p, 'spearman']:.3f} / {by_predictor.loc[p, 'pearson']:.3f}" for p in PREDICTORS]
        lines.append(f"| {NAMES[language]} | {int(winner.n_types):,} | " + " | ".join(cells)
                     + f" | {PREDICTORS[winner.predictor]} ({winner.wmse:.3f}) |")
    return lines


def heatmap(metrics, target):
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 13.4), layout="constrained")
    plotted = pd.concat([primary_scores(metrics, outcome) for outcome in ("characters", "phonemes")])
    scale = max(.25, np.ceil(np.nanmax(np.abs(plotted[["spearman", "pearson"]].to_numpy())) * 20) / 20)
    image = None
    for row, outcome in enumerate(("characters", "phonemes")):
        for col, measure in enumerate(("spearman", "pearson")):
            grid = primary_scores(metrics, outcome).pivot(index="language", columns="predictor", values=measure)
            grid = grid.reindex(columns=list(PREDICTORS), index=[lang for lang in LANGUAGES if lang in grid.index])
            ax = axes[row, col]
            ax.set_title(f"{outcome.title()} / {measure.title()}", fontsize=13, pad=13)
            if grid.empty:
                ax.axis("off")
                continue
            image = ax.imshow(grid, aspect="auto", cmap="RdBu", vmin=-scale, vmax=scale)
            for i, values in enumerate(grid.to_numpy()):
                for j, value in enumerate(values):
                    if np.isfinite(value):
                        color = "white" if abs(value) >= scale * .72 else "#18202b"
                        rounded = 0.0 if abs(value) < .005 else value
                        ax.text(j, i, f"{rounded:.2f}", ha="center", va="center", color=color, fontsize=9)
            ax.set_xticks(range(len(PREDICTORS)), labels=PREDICTORS.values())
            ax.set_yticks(range(len(grid)), labels=[NAMES[lang] for lang in grid.index])
            ax.tick_params(axis="both", length=0)
    if image is not None:
        fig.colorbar(image, ax=axes.ravel(), shrink=.65, label="Correlation")
    fig.suptitle("Wiki40B word length with interpolated word trigrams", fontsize=17)
    fig.savefig(target, dpi=150)
    plt.close(fig)


def render(metrics, coverage, ready, english):
    lines = [
        "# Multilingual Wiki40B word-length replication with trigrams", "",
        f"**Completed languages: {len(ready)} of {len(LANGUAGES)}.** "
        + ("The shared tables contain all twelve remaining languages." if len(ready) == len(LANGUAGES)
           else "Tables contain the languages with completed scoring and analysis."), "",
        "The experiment uses the original Wiki40B splits, wordform filters, and training-frequency rankings.",
        "Each language uses a word-level KenLM trigram with interpolated modified Kneser–Ney, trained on its",
        "whole training split. Context resets at each article boundary. The original paper estimated its main",
        "contextual predictors with UnigramLM transformers, so this run tests the n-gram adaptation of that analysis.", "",
        "Each predictor cell shows **Spearman ρ / Pearson r**, with one vote per type. The last column uses",
        "the frequency-weighted squared error with a zero-intercept scale fit. Each condition compares all five",
        "predictors on the same word types.", "",
        "## Characters in the alphabetic vocabulary", "",
    ]
    lines.extend(table_lines(primary_scores(metrics, "characters")))
    lines += ["", "## Phonemes from language-specific eSpeak-NG pronunciations", ""]
    lines.extend(table_lines(primary_scores(metrics, "phonemes")))
    lines += [
        "", "## English-reference duration sensitivity", "",
        "This proxy adds the twelve durations from the English figure for exact IPA segment matches.",
        "Each row uses only pronunciations fully covered by those twelve values, with at least five eligible types.",
        "The available sample varies by language. The timing scale is shared with the English figure.", "",
    ]
    lines.extend(table_lines(metrics.query("vocabulary == 'english_figure_complete_case'")))
    if len(english):
        lines += ["", "## English trigram reference", "",
                  "The completed English trigram used the same predictors and scoring scales for letter count.", "",
                  "| Predictor | Spearman | Pearson | WMSE |", "|---|---:|---:|---:|"]
        for row in english.itertuples():
            lines.append(f"| {PREDICTORS[row.predictor]} | {row.spearman:.3f} | {row.pearson:.3f} | {row.wmse:.3f} |")
    lines += ["", "## Test and pronunciation coverage", "",
              "| Language | Test words | OOV | Bits per raw character | Alphabetic types | Phoneme coverage | English figure coverage |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in coverage.itertuples():
        lines.append(f"| {NAMES[row.language]} | {row.test_scored_words:,} | {row.test_oov_words / row.test_scored_words:.2%} | "
                     f"{row.bits_per_raw_character:.3f} | {row.alphabetic_test_types:,} | {row.phoneme_types:,} / {row.primary_types:,} | "
                     f"{row.english_figure_duration_types:,} / {row.primary_types:,} |")
    russian = coverage.loc[coverage.language.eq("ru")]
    if len(russian):
        lines += ["", f"The pinned Russian test split has {int(russian.nominal_test_documents.iloc[0]):,} articles and produced "
                  f"{int(russian.test_scored_words.iloc[0]):,} scored whitespace words. "
                  f"The paper’s Table 1 reports {PUBLISHED_TEST_TOKENS['ru']:,} tokens for its unfiltered Russian evaluation. "
                  "The complete pinned test split was used here."]
    lines += [
        "", "## Measurement details", "",
        f"- The pinned Hugging Face revision is {REVISION}. Per-language manifests record verified SHA-256 digests.",
        "- The twelve non-English configurations store articles as escaped UTF-8 byte strings. The export decodes",
        "  those strings before applying the released article-marker and whitespace normalization.",
        "- Orthographic length counts Unicode code points, including Hangul syllable blocks in Korean. The alphabet",
        "  lookup follows the released analysis, including its script fallbacks.",
        "- Phone counts use language-specific eSpeak-NG boundaries. These are G2P estimates for written forms, including",
        "  forms with ambiguous pronunciations such as unvocalized Hebrew and stress-ambiguous Russian.",
        "- The complete-case duration sensitivity uses the English figure as a common reference. Language-specific",
        "  timing estimates require matched duration data.",
        "- The CSVs include 10k and punctuation-filter checks, primary-condition confidence intervals, held-out-type",
        "  errors, partial correlations, and pairwise predictor differences.",
        "", "[Pimentel et al. (2023)](https://aclanthology.org/2023.emnlp-main.137/) · "
        "[Released analysis](https://github.com/tpimentelms/optimality-of-word-lengths) · [Google Wiki40B](https://huggingface.co/datasets/google/wiki40b)", "",
    ]
    return "\n".join(lines)


def main():
    target = Path("results")
    target.mkdir(exist_ok=True)
    roots = {lang: Path("runs") / lang for lang in LANGUAGES}
    ready = [lang for lang, root in roots.items() if (root / "complete").is_file()]
    if not ready:
        print("Waiting for the first completed language.")
        return
    tables = {}
    for name in ("metrics", "objectives", "partial_correlations", "pairwise"):
        aggregate = pd.concat([pd.read_csv(roots[lang] / "results" / f"{name}.csv") for lang in ready], ignore_index=True)
        aggregate.to_csv(target / f"{name}.csv", index=False)
        tables[name] = aggregate
    coverage = pd.DataFrame([json.loads((roots[lang] / "results" / "coverage.json").read_text()) for lang in ready])
    coverage["published_table1_unfiltered_tokens"] = coverage.language.map(PUBLISHED_TEST_TOKENS)
    coverage.to_csv(target / "coverage.csv", index=False)
    pronunciations = pd.concat([
        pd.read_csv(roots[lang] / "results" / "pronunciations.csv").assign(language=lang) for lang in ready
    ], ignore_index=True)
    if pronunciations.duplicated(["language", "word"]).any():
        raise ValueError("Pronunciation table contains duplicate language/word pairs.")
    pronunciations.to_csv(target / "pronunciations.csv.gz", index=False, compression={"method": "gzip", "mtime": 1})
    manifests = {lang: json.loads((Path("manifests") / f"{lang}.json").read_text()) for lang in ready}
    (target / "source_manifests.json").write_text(json.dumps(manifests, indent=2) + "\n")
    environment = dict(
        espeak_ng_version=EspeakBackend.version(),
        kenlm_commit=Path("../logs/kenlm-commit.txt").read_text().strip(),
        packages={name: version(name) for name in ("kenlm", "phonemizer", "pandas", "numpy", "scipy", "homoglyphs")},
    )
    (target / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    metrics = tables["metrics"]
    for lang in ready:
        part = metrics.query("language == @lang and vocabulary == 'alphabet_top25000'")
        if len(part) != len(PREDICTORS) or part.n_types.nunique() != 1:
            raise ValueError(f"Incomplete matched comparison for {lang}")
    objectives = tables["objectives"]
    np.testing.assert_allclose(objectives[["E_throughput", "I_throughput"]], 1, rtol=0, atol=1e-12)
    if not (objectives.E_objective <= objectives.E_best_feasible_benchmark + 1e-9).all():
        raise ValueError("An occurrence-weighted UID value exceeds its feasible benchmark.")
    path = Path("../results/metrics.csv")
    english = pd.read_csv(path).query("vocabulary == 'matched_letters' and lm_id == 'kenlm_3gram_mkn'") \
        if path.is_file() else pd.DataFrame()
    (target / "REPORT.md").write_text(render(metrics, coverage, ready, english), encoding="utf-8")
    heatmap(metrics, target / "correlations.png")
    print(f"Verified {len(ready)} languages, {len(metrics)} metric rows and UID throughput constraints.", flush=True)


if __name__ == "__main__":
    main()
