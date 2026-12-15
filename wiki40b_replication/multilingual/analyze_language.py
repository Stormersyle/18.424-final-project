"""Evaluate the original and new predictors on a full-split KenLM run."""

import argparse
import json
from pathlib import Path
import string

from homoglyphs import Categories, Languages
import numpy as np
import pandas as pd
from phonemizer import phonemize
from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator

from download import LANGUAGES
from evaluation import evaluation_rows, objectives


FALLBACK_SCRIPTS = {"et": "LATIN", "he": "HEBREW", "ko": "HANGUL", "no": "LATIN"}
PUNCTUATION = frozenset(string.punctuation)
CONFIG = {"seed": 7, "bootstrap_replicates": 199}
FIGURE_IPA = {
    "AA": ("ɑ",), "AE": ("æ",), "AH": ("ə", "ʌ"), "EH": ("ɛ",),
    "IH": ("ɪ",), "IY": ("i",), "AW": ("aʊ",), "CH": ("tʃ",),
    "F": ("f",), "L": ("l",), "N": ("n",), "SH": ("ʃ",),
}


def get_alphabet(language):
    """Use the same lookup and script fallback as the released analysis."""
    try:
        return frozenset(Languages.get_alphabet([language]))
    except ValueError:
        return frozenset(Categories.get_alphabet([FALLBACK_SCRIPTS[language]]))


def pronunciation_table(words, language):
    voice = "nb" if language == "no" else language
    if voice not in EspeakBackend.supported_languages():
        raise ValueError(f"No eSpeak-NG voice {voice} for {language}")
    pronunciation = phonemize(
        list(words), language=voice, backend="espeak",
        separator=Separator(phone=" ", word="|"), strip=True,
        preserve_empty_lines=True, language_switch="remove-utterance",
    )
    if len(pronunciation) != len(words):
        raise ValueError(f"Pronunciation/word alignment failed for {language}")
    words = list(words)
    segments = [value.replace("|", " ").split() for value in pronunciation]
    counts = [len(phones) if phones else None for phones in segments]
    figure = pd.read_csv(Path(__file__).resolve().parents[1] / "figure_phone_durations.csv")
    timings = {phone: row.mean_ms for row in figure.itertuples() for phone in FIGURE_IPA[row.phoneme]}
    # IPA tie bars encode the same joined segment; vowel length and other modifiers are retained.
    normalized = [[phone.replace("͡", "").replace("͜", "") for phone in seq] for seq in segments]
    figure_ms = [sum(timings[phone] for phone in seq) if seq and set(seq) <= timings.keys() else None
                 for seq in normalized]
    return pd.DataFrame(dict(
        word=words, phones=[" ".join(phones) for phones in segments],
        phonemes=counts, english_figure_reference_ms=figure_ms, voice=voice,
    ))


def evaluate(frame, outcomes, language, vocabulary, bootstrap):
    fits, audit = objectives(frame, r=1)
    fits.rename(columns={"A_zipf": "A_zipf_within_sample_bits", "q_train": "q_train_within_sample"}, inplace=True)
    fits["A_zipf"] = fits.zipf_full
    fits["q_train_global"] = np.exp2(-fits.zipf_full)
    audit = {key.replace("A_", "A_within_sample_", 1) if key.startswith("A_") else key: val
             for key, val in audit.items()}
    audit["A_global_code_probability_mass_on_subset"] = fits.q_train_global.sum()
    audit["A_global_code_mean_under_test_p_bits"] = fits.p_w @ fits.A_zipf
    ids = dict(language=language, vocabulary=vocabulary, lm_id="kenlm_3gram_mkn")
    metrics, partial, pairs = [], [], []
    for outcome in outcomes:
        rows, adjusted, paired, _ = evaluation_rows(fits, outcome, ids, CONFIG, bootstrap=bootstrap)
        metrics.extend(rows)
        partial.extend(adjusted)
        pairs.extend(paired)
    return fits.assign(**ids), dict(ids, **audit), metrics, partial, pairs


def analyze(language):
    base = Path("runs") / language
    results = base / "results"
    heldout = pd.read_parquet(results / "ngram_test.parquet")
    frequencies = pd.read_parquet(results / "word_frequencies.parquet")
    table = heldout.merge(frequencies, on="word", validate="1:1")
    if len(table) != len(heldout):
        raise ValueError(f"Missing training-frequency row for a scored test type in {language}")
    table = table.loc[np.isfinite(table.mu) & np.isfinite(table.m) & table.mu.gt(0)].copy()
    q = table.train_count + 1
    table["zipf_full"] = -np.log2(q / q.sum())
    table["characters"] = table.word.str.len()
    table.sort_values(["train_count", "word"], ascending=[False, True], inplace=True)
    alphabet = get_alphabet(language)
    eligible = table.loc[table.word.map(lambda word: not (set(word) - alphabet))]
    primary = eligible.head(25000)
    if len(primary) < 5:
        raise ValueError(f"Too few alphabetic test types for {language}")
    pronunciation = pronunciation_table(primary.word, language)
    pronunciation.to_csv(results / "pronunciations.csv", index=False)
    matched = primary.merge(pronunciation.dropna(subset=["phonemes"]), on="word", validate="1:1")
    complete_durations = matched.dropna(subset=["english_figure_reference_ms"])
    conditions = [
        (primary, ("characters",), "alphabet_top25000", True),
        (matched, ("characters", "phonemes"), "matched_phoneme_top25000", True),
        (eligible.head(10000), ("characters",), "alphabet_top10000", False),
        (table.loc[table.word.map(lambda word: not (set(word) & PUNCTUATION))].head(25000),
         ("characters",), "no_ascii_punctuation_top25000", False),
        (table.head(25000), ("characters",), "all_words_top25000", False),
        (complete_durations, ("english_figure_reference_ms",), "english_figure_complete_case", True),
    ]
    predictions, audits, metrics, partial, pairwise = [], [], [], [], []
    for sample, outcomes, name, bootstrap in conditions:
        if len(sample) < 5:
            continue
        fitted, audit, scores, adjusted, pairs = evaluate(sample, outcomes, language, name, bootstrap)
        predictions.append(fitted)
        audits.append(audit)
        metrics.extend(scores)
        partial.extend(adjusted)
        pairwise.extend(pairs)
    scores = pd.DataFrame(metrics)
    scores["legacy_root_wmse"] = np.sqrt(scores.wmse)
    scores.to_csv(results / "metrics.csv", index=False)
    pd.DataFrame(partial).to_csv(results / "partial_correlations.csv", index=False)
    pd.DataFrame(pairwise).to_csv(results / "pairwise.csv", index=False)
    pd.DataFrame(audits).to_csv(results / "objectives.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(results / "word_predictors.parquet", index=False)
    model = json.loads((results / "ngram_test.json").read_text())
    raw = json.loads((base / "raw_stats.json").read_text())
    coverage = dict(
        language=language, alphabet_size=len(alphabet), all_test_types=len(table),
        alphabetic_test_types=len(eligible), primary_types=len(primary), phoneme_types=len(matched),
        english_figure_duration_types=len(complete_durations),
        nominal_test_documents=raw["test"]["articles"], train_word_tokens=raw["train"]["whitespace_tokens"],
        test_scored_words=model["word_tokens"], test_oov_words=model["oov_word_tokens"],
        mean_word_bits=model["mean_word_bits"],
        bits_per_raw_character=model["model_surprisal_bits"] / (raw["test"]["characters"] + raw["test"]["articles"]),
        espeak_voice="nb" if language == "no" else language,
    )
    (results / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(json.dumps(coverage, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=LANGUAGES)
    analyze(parser.parse_args().language)
