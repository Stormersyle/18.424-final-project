"""Validate the completed word-model runs and write a portable report and CSVs."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from paths import BUCKEYE, LANGUAGES, WORK
from wiki_eval import LENGTH_VERSION


MODELS = dict(bigram="2-gram", trigram="3-gram", cbow="CBOW", skipgram="Skip-gram")
PREDICTORS = dict(zipf="Zipf", piantadosi="Piantadosi", pimentel="Pimentel", rms="RMS", uid="Full-variance UID")
OUTCOMES = dict(letters="Letters", phonemes="Phonemes", duration_ms="Summed phone duration")
SCOPES = ("original", "known_neural_target")
BUCKEYE_SCOPES = (*SCOPES, "known_all_targets")
LANGUAGE_NAMES = dict(zip(LANGUAGES, ("English", "German", "Spanish", "Russian", "Italian", "Dutch", "Finnish",
                                     "Greek", "Hebrew", "Korean", "Norwegian", "Estonian", "Turkish"), strict=True))


def load_json(path):
    return json.loads(path.read_text())


def collect(allow_partial):
    metrics, audits, pairs, coverage, models = [], [], [], [], []
    runs = [("Buckeye", "en", split, BUCKEYE / "results" / f"split_{split}") for split in range(3)]
    runs += [("Wiki40B", lang, 0, WORK / "wiki" / lang / "results") for lang in LANGUAGES]
    finished = []
    for corpus, language, split, path in runs:
        marker = path / "complete"
        complete = marker.exists() and (corpus == "Buckeye" or marker.read_text() == LENGTH_VERSION)
        if not complete:
            if allow_partial:
                continue
            raise ValueError(f"Incomplete run {corpus}/{language}/{split}")
        index = dict(corpus=corpus, language=language, split_index=split)
        covered = load_json(path / "coverage.json")
        encoded = path if corpus == "Buckeye" else path.parent
        covered.update(load_json(encoded / "encoding.json"))
        for lm in ("cbow", "skipgram"):
            models.append(dict(**index, **load_json(encoded / f"{lm}.json")))
        for scope in (BUCKEYE_SCOPES if corpus == "Buckeye" else SCOPES):
            here = path / scope
            if scope == "known_all_targets" and not (here / "complete").exists():
                if allow_partial:
                    continue
                raise ValueError(f"Incomplete all-model-known evaluation for Buckeye split {split}")
            tables = [pd.read_csv(here / f"{name}.csv") for name in ("metrics", "objectives", "pairwise")]
            table, objective, pair = tables
            table.outcome = table.outcome.replace({"duration_sum_ms": "duration_ms"})
            table.vocabulary = table.outcome
            for detail in (objective, pair):
                detail.vocabulary = detail.vocabulary.replace({"duration_sum_ms": "duration_ms"})
                if "outcome" in detail:
                    detail.outcome = detail.outcome.replace({"duration_sum_ms": "duration_ms"})
            check(table, objective, f"{corpus}/{language}/{split}/{scope}")
            metrics.append(table)
            audits.append(objective)
            pairs.append(pair)
        coverage.append(dict(covered, **index))
        if corpus == "Wiki40B":
            finished.append(language)
    return (*(pd.concat(data, ignore_index=True) for data in (metrics, audits, pairs)), coverage, models, finished)


def check(metrics, objectives, label):
    expected = {(outcome, lm, predictor) for outcome in OUTCOMES for lm in MODELS for predictor in PREDICTORS}
    observed = set(metrics[["outcome", "lm_id", "predictor"]].itertuples(index=False, name=None))
    if expected != observed or len(metrics) != len(expected) or len(objectives) != 12:
        raise ValueError(f"Incomplete model/predictor/outcome matrix for {label}")
    if not np.isfinite(metrics[["spearman", "pearson", "wmse"]]).all().all():
        raise ValueError(f"Nonfinite evaluation for {label}")
    for _, group in metrics.groupby("outcome"):
        if group[["n_types", "n_tokens"]].nunique().max() != 1:
            raise ValueError(f"Unequal type/token support for {label}")
        zipf = group.loc[group.predictor.eq("zipf"), ["spearman", "pearson", "wmse"]].to_numpy()
        np.testing.assert_allclose(zipf, np.broadcast_to(zipf[0], zipf.shape), atol=1e-10)
    np.testing.assert_allclose(objectives.E_throughput, 1, atol=1e-12)
    if not (objectives.E_objective <= objectives.E_best_feasible_benchmark + 1e-9).all():
        raise ValueError(f"UID feasible benchmark failed for {label}")


def matrix(metrics, wiki=False):
    head = ["Language"] if wiki else []
    head += ["Model", "Types", *PREDICTORS.values(), "Lowest WMSE"]
    result = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"]
    for lang in (LANGUAGES if wiki else ("en",)):
        for model, label in MODELS.items():
            group = metrics.loc[metrics.language.eq(lang) & metrics.lm_id.eq(model)].set_index("predictor")
            if group.empty:
                continue
            row = [LANGUAGE_NAMES[lang]] if wiki else []
            row += [label, f"{group.n_types.iloc[0]:,}"]
            row += [f"{group.at[p, 'spearman']:.3f} / {group.at[p, 'pearson']:.3f}" for p in PREDICTORS]
            best = group.wmse.idxmin()
            row += [f"{PREDICTORS[best]} ({group.at[best, 'wmse']:,.3f})"]
            result.append("| " + " | ".join(row) + " |")
    return "\n".join(result) + "\n"


def wiki_summary(metrics):
    rows = ["| Outcome | Model | Best contextual ρ, median | Best contextual r, median | Zipf ρ/r median | Contextual wins ρ / r / WMSE |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    for outcome, title in OUTCOMES.items():
        for model, label in MODELS.items():
            x = metrics.loc[metrics.outcome.eq(outcome) & metrics.lm_id.eq(model)]
            ranks = x.loc[~x.predictor.eq("zipf")].groupby("language").agg(
                spearman=("spearman", "max"), pearson=("pearson", "max"), wmse=("wmse", "min"))
            zipf = x.loc[x.predictor.eq("zipf")].set_index("language").reindex(ranks.index)
            wins = [(ranks.spearman > zipf.spearman + 1e-10).sum(),
                    (ranks.pearson > zipf.pearson + 1e-10).sum(), (ranks.wmse < zipf.wmse - 1e-10).sum()]
            rows.append(f"| {title} | {label} | {ranks.spearman.median():.3f} | {ranks.pearson.median():.3f} | "
                        f"{zipf.spearman.median():.3f} / {zipf.pearson.median():.3f} | {' / '.join(map(str, wins))} |")
    return "\n".join(rows) + "\n"


def report(metrics, coverage, wiki_languages):
    original = metrics.loc[metrics.scope.eq("original") & metrics.split_index.eq(0)]
    buckeye = original.loc[original.corpus.eq("Buckeye")]
    wiki = original.loc[original.corpus.eq("Wiki40B")]
    sections = ["# Word length with 2-grams, 3-grams, CBOW and skip-gram\n",
                f"Wiki40B languages completed **{len(wiki_languages)} / {len(LANGUAGES)}**. Buckeye completed all three original speaker splits.\n",
                "Each predictor cell shows **Spearman ρ / Pearson r**, across word types. The last column gives the lowest frequency-weighted squared error (WMSE) in that row after fitting a scale through the origin. All four models use identical test types and tokens within each outcome.\n",
                "[Full scores](metrics.csv) · [Coverage](coverage.csv) · [Paired comparisons](pairwise.csv) · [UID optimizer audit](objectives.csv) · [Neural scoring audit](neural_scoring.csv)\n",
                "## Buckeye primary split\n",
                "The primary split has 1,664 types and 35,863 tokens. The neural vocabulary contains 1,504 of those types, covering 35,454 tokens. All three speaker splits and the analysis restricted to known neural targets are in the CSV.\n"]
    for outcome, title in OUTCOMES.items():
        sections += [f"### {title}\n", matrix(buckeye.loc[buckeye.outcome.eq(outcome)])]
    across = metrics.loc[metrics.corpus.eq("Buckeye") & metrics.predictor.eq("piantadosi")]
    means = across.groupby(["scope", "outcome", "lm_id"]).spearman.mean()
    sensitivity = ["| Outcome | Target scope | 2-gram | 3-gram | CBOW | Skip-gram |",
                   "| --- | --- | ---: | ---: | ---: | ---: |"]
    for outcome, title in OUTCOMES.items():
        for scope, label in zip(BUCKEYE_SCOPES, ("Original", "Known neural targets", "Known to all four models"), strict=True):
            if scope not in across.scope.values:
                continue
            numbers = " | ".join(f"{means[scope, outcome, lm]:.3f}" for lm in MODELS)
            sensitivity.append(f"| {title} | {label} | {numbers} |")
    sections += ["### Buckeye sensitivity to unknown target words\n",
                 "The table gives Piantadosi’s Spearman ρ averaged across the three speaker splits. The exact split-level coefficients for all predictors are in the full scores.\n",
                 "\n".join(sensitivity) + "\n"]
    if wiki_languages:
        sections += ["## Wiki40B across languages\n",
                     "For each model and outcome, the table summarizes the median across languages of the strongest contextual predictor in each language. A contextual win means at least one of the four contextual predictors beats Zipf under the named metric. Predictor selection is descriptive and may differ across languages and metrics.\n",
                     wiki_summary(wiki)]
        for outcome, title in OUTCOMES.items():
            sections += [f"### {title}\n", matrix(wiki.loc[wiki.outcome.eq(outcome)], wiki=True)]
        counts = ["| Language | Types | Phoneme counts | Duration sums | Known neural targets |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for c in coverage:
            if c["corpus"] == "Wiki40B":
                counts.append(f"| {LANGUAGE_NAMES[c['language']]} | {c['common_types']:,} | {c['phoneme_types']:,} | "
                              f"{c['duration_types']:,} | {c['known_types']:,} |")
        sections += ["### Type coverage\n", "\n".join(counts) + "\n",
                     "[Non-English voice phone means and observation counts](phone_means.csv)\n"]
    sections += ["## Methods\n",
                 "- Buckeye uses the original speaker partitions and matching rule (alphabetic forms with all three length measures and at least two held-out tokens). Both n-grams use the original Kneser–Ney implementation, which pools training singletons into its unknown category. The neural models retain training singletons and train for ten passes on each split. The `known_all_targets` sensitivity keeps only types known to every model. Buckeye durations sum the mean phone intervals estimated from the split’s training-speaker annotations.",
                 "- Wiki40B uses the previous full train and test exports from Google’s pinned Hugging Face revision `06bfe584d8193cf58f79c6354ecc2a2b94a7deea` and the previous 25,000 ranked alphabetic evaluation types per language. The 2-grams and 3-grams use KenLM modified Kneser–Ney. The 3-gram scores were reused from the prior full-split run. Each neural model trains for one pass over each full training export. Encoded token counts in the coverage CSV include article boundaries. The pinned Russian test split yields 15,824,161 scored whitespace words. Pimentel et al. report 31,624,777 evaluation tokens for Russian in Table 1. [Paper](https://aclanthology.org/2023.emnlp-main.137/)",
                 "- CBOW averages the embeddings of up to two preceding words. Skip-gram fits both one-step and two-step forward targets and averages their normalized target probabilities at test time. Both models use 96-dimensional input embeddings, adaptive softmax, and a training vocabulary of up to 65,534 word types plus boundary and unknown symbols. Training uses AdamW, seed 42, a learning rate declining from 0.004 toward 0.0004, and batch sizes of 2,048 encoded positions for Buckeye and 32,768 for Wiki40B. Context resets at each Buckeye speech segment or Wiki40B article. The `known_neural_target` rows exclude unknown target types for all models. Unknown context words can still occur.",
                 "- Letters are Unicode code points for Wiki40B. English Wiki40B uses the previous canonical-pronunciation counts and sums the supplied figure’s timings where possible, with Buckeye-derived means for the remaining covered phones. For the other twelve languages, phonemizer and eSpeak-NG provide canonical segment counts. Timing is a synthetic voice estimate. At 175 words per minute, onset intervals of 5 to 350 ms were sampled from up to 16,384 frequent alphabetic training types per language. Only aligned canonical and synthesized sequences contributed phone means. Alignment restores length marks and groups detached secondary-articulation events. Duration sums require a mean for every phone in a type. Cross-language WMSE for durations depends on each voice’s timing scale.",
                 "- With held-out surprisal $s=-\\log_2 P(w\\mid c)$, $\\mu_w=E[s\\mid w]$ and $m_w=E[s^2\\mid w]$. The predictors are add-one training-frequency surprisal (Zipf), $\\mu_w$ (Piantadosi), $m_w/\\mu_w$ (Pimentel), $\\sqrt{m_w}$ (RMS), and the positive length solution minimizing the token-weighted variance of $s/\\ell_w$ under the reference throughput constraint. The UID solve was checked against its KKT residual, throughput, and feasible benchmark on each matched sample.",
                 "- Confidence intervals use 199 paired word-type bootstrap replicates with fixed predictors. The CSV also gives disjoint-calibration-type WMSE. Neural lexical bit rates include a pooled unknown category, so they are most directly comparable between CBOW and skip-gram.",
                 "\n[Pimentel et al. (2023)](https://aclanthology.org/2023.emnlp-main.137/) · [Mikolov et al. (2013)](https://arxiv.org/abs/1301.3781) · [Google Wiki40B](https://huggingface.co/datasets/google/wiki40b)\n"]
    return "\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--output", type=Path, default=WORK / "results")
    args = parser.parse_args()
    if args.wait:
        while not ((WORK / "logs" / "wiki-analysis.ok").exists() and all(
                (BUCKEYE / "results" / f"split_{i}" / "known_all_targets" / "complete").exists() for i in range(3))):
            time.sleep(15)
    metrics, audits, pairs, coverage, models, languages = collect(args.partial)
    args.output.mkdir(parents=True, exist_ok=True)
    for label, table in [("metrics", metrics), ("objectives", audits), ("pairwise", pairs),
                         ("coverage", pd.DataFrame(coverage).drop(columns="speakers", errors="ignore")),
                         ("neural_scoring", pd.DataFrame(models))]:
        table.to_csv(args.output / f"{label}.csv", index=False)
    (args.output / "coverage.json").write_text(json.dumps(coverage, indent=2, ensure_ascii=False) + "\n")
    phone_tables = [pd.read_csv(WORK / "wiki" / lang / "synthetic_phone_means.csv").assign(language=lang)
                    for lang in languages if lang != "en"]
    if phone_tables:
        pd.concat(phone_tables, ignore_index=True).to_csv(args.output / "phone_means.csv", index=False)
    (args.output / "REPORT.md").write_text(report(metrics, coverage, languages), encoding="utf-8")
    print(f"Validated {len(metrics):,} score rows, {len(audits):,} objective rows, {len(pairs):,} paired rows. "
          f"Wiki40B languages: {len(languages)}/{len(LANGUAGES)}.", flush=True)
    if not args.partial:
        (args.output / "complete").touch()


if __name__ == "__main__":
    main()
