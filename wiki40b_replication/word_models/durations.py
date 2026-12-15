"""Sum fixed-voice, language-specific phoneme means for Wiki40B types."""

import subprocess
import unicodedata

import pandas as pd
from phonemizer import phonemize
from phonemizer.separator import Separator

from paths import ROOT, WORK, directory


def normalize_phone(phone):
    return unicodedata.normalize("NFC", phone.translate(str.maketrans("", "", "ˈˌ͜͡\u200d\u200c")))


def aligned_spans(canonical, events):
    """Restore canonical length marks and group detached secondary articulation events."""
    canonical = [normalize_phone(p) for p in canonical.replace("|", " ").split()]
    grouped = []
    for line in events.splitlines():
        phone, ms = line.split("\t")
        phone, ms = normalize_phone(phone), int(ms)
        if phone in {"ʲ", "ʷ", "ˠ", "ˤ", "ː"} and grouped:
            base, duration = grouped.pop()
            grouped.append((base + phone, duration + ms))
        elif phone:
            grouped.append((phone, ms))
    if [p.removesuffix("ː") for p in canonical] == [p.removesuffix("ː") for p, _ in grouped]:
        return [(p, event[1]) for p, event in zip(canonical, grouped, strict=True)]
    return []


def voice_times(language, encoded, pronunciation):
    vocabulary = (encoded / "vocabulary.txt").read_text(encoding="utf-8").splitlines()
    # Estimate each segment average on training vocabulary independently of the selected test words.
    sample = [word for word in vocabulary if word.isalpha()][:16384]
    voice = {"no": "nb"}.get(language, language)
    phones = subprocess.run([WORK / "phone_timing", voice],
                            input="\n".join(sample) + "\n", text=True, encoding="utf-8",
                            capture_output=True, check=True)
    sequences = phonemize(sample, language=voice, backend="espeak", separator=Separator(phone=" ", word="|"),
                          strip=True, preserve_empty_lines=True, language_switch="remove-utterance")
    groups = [[]]
    for line in phones.stdout.splitlines():
        if line:
            groups[-1].append(line)
        else:
            groups.append([])
    if len(sequences) != len(sample) or len(groups) != len(sample) + 1 or groups[-1]:
        raise ValueError(f"Timing/word alignment failed for {language}")
    aligned = [aligned_spans(canonical, "\n".join(events))
               for canonical, events in zip(sequences, groups[:-1], strict=True)]
    observations = [event for word in aligned for event in word]
    spans = pd.DataFrame(observations, columns=["ipa", "ms"])
    if spans.empty:
        raise ValueError(f"No valid timing events for {language}")
    summary = spans.groupby("ipa").ms.agg(["mean", "median", "size"]).rename_axis("ipa").reset_index()
    summary.to_csv(encoded / "synthetic_phone_means.csv", index=False)
    print(f"{language}: aligned {sum(bool(word) for word in aligned):,} of {len(sample):,} timing words.", flush=True)
    means = summary.set_index("ipa")["mean"].to_dict()
    sequence = pronunciation.phones.fillna("").map(lambda value: [normalize_phone(p) for p in value.split()])
    missing = sequence.map(lambda phones: sorted(set(phones) - means.keys()))
    timings = [sum(means[p] for p in seq) if seq and not absent else None
               for seq, absent in zip(sequence, missing, strict=True)]
    return pronunciation.assign(
        duration_ms=timings, duration_source="espeak_ng_voice_175_wpm",
        missing_timing_phones=missing.map(" ".join),
    )


def wiki_lengths(language, encoded):
    if language == "en":
        table = pd.read_csv(ROOT / "results" / "pronunciations.csv", keep_default_na=False,
                            na_values={"phonemes": [""], "figure_and_buckeye_ms": [""]})
        table = table.rename(columns={"figure_and_buckeye_ms": "duration_ms", "pronunciation": "phones"})
        return table.assign(duration_source="english_figure_plus_buckeye")
    table = pd.read_csv(directory(language) / "results" / "pronunciations.csv", keep_default_na=False,
                        na_values={"phonemes": [""]})
    return voice_times(language, encoded, table)
