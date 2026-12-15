"""Read native Buckeye label files and estimate lexical lengths."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

import cmudict
import numpy as np
import pandas as pd


ANNOTATIONS = {".words", ".phones", ".log", ".txt"}
RECORDING = re.compile(r"s\d{4}[a-z]?", re.I)
OFFSET = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+\d+(?:\s+(.*))?$")
POS_CONTINUATION = re.compile(r"^\s*;\s*(?:null|[A-Z$]+(?:_[A-Z$]+)*)\s*$")
LEXICAL = re.compile(r"[^\W\d_]+(?:['-][^\W\d_]+)*", re.UNICODE)
FILLERS = {"uh", "ah", "um", "mm", "hm"}
CMU_PHONES = {phone.lower() for phone, _ in cmudict.phones()}
BUCKEYE_SYLLABIC = {"el", "em", "en"}


def decode(data):
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def annotation_files(root):
    """Find annotation pairs on disk or in nested release ZIPs."""
    records = defaultdict(dict)

    def register(name, raw, source):
        path = Path(name)
        recording = path.stem.lower()
        suffix = path.suffix.lower()
        if suffix not in ANNOTATIONS or not RECORDING.fullmatch(recording):
            return
        old = records[recording].get(suffix)
        if old is not None and old[0] != raw:
            raise ValueError(f"Conflicting {recording}{suffix}: {old[1]} and {source}")
        records[recording][suffix] = (raw, source)

    def scan_zip(archive, source, depth=0):
        for name in sorted(archive.namelist()):
            path = Path(name)
            if path.suffix.lower() == ".zip" and "__MACOSX" not in path.parts:
                if depth >= 5:
                    raise ValueError(f"Unexpected ZIP nesting in {source}")
                with ZipFile(BytesIO(archive.read(name))) as nested:
                    scan_zip(nested, f"{source}!{name}", depth + 1)
            elif RECORDING.fullmatch(path.stem) and path.suffix.lower() in ANNOTATIONS:
                register(name, archive.read(name), f"{source}!{name}")

    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__MACOSX" in path.parts:
            continue
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                scan_zip(archive, str(path))
        elif path.suffix.lower() in ANNOTATIONS and RECORDING.fullmatch(path.stem):
            register(path.name, path.read_bytes(), str(path))
    if not records:
        raise FileNotFoundError(f"No native Buckeye annotations in {root}. Add the licensed archives or extracted release.")
    incomplete = [name for name, files in records.items() if not {".words", ".phones"} <= files.keys()]
    if incomplete:
        raise ValueError(f"Missing .words/.phones pairs for {', '.join(incomplete)}")
    return records


def labels(raw, source):
    """Offsets are seconds from the recording start and mark right boundaries."""
    lines = decode(raw).splitlines()
    header_end = next((i for i, line in enumerate(lines) if line.lstrip().startswith("#")), None)
    if header_end is None:
        raise ValueError(f"No ESPS header terminator: {source}")
    # Some released lines wrap the POS field onto a separate physical line.
    entries = []
    for number, line in enumerate(lines[header_end + 1:], header_end + 2):
        if source.endswith(".words") and POS_CONTINUATION.fullmatch(line) and entries:
            original_number, original = entries[-1]
            candidate = OFFSET.fullmatch(original)
            if candidate and (original.count(";") == 2 or (
                original.count(";") == 0 and (candidate[2] or "").startswith(("<", "{"))
            )):
                entries[-1] = (original_number, original.rstrip() + line.strip())
                continue
        if line.strip():
            entries.append((number, line))
    previous = 0.0
    for number, line in entries:
        match = OFFSET.fullmatch(line)
        if match is None:
            raise ValueError(f"Invalid ESPS offset at {source}:{number}")
        end = float(match[1])
        label = (match[2] or "").strip()
        # Release s1801a has two labels with identical offsets on the same line.
        embedded_start = re.search(r"\s+(-?\d+\.\d+)\s+\d+\s+(\{B_TRANS\}.*)$", label)
        if embedded_start and float(embedded_start[1]) == end:
            yield number, previous, end, label[:embedded_start.start()]
            label = embedded_start[2]
            previous = end
        yield number, previous, end, label
        previous = end


def normalize(text):
    return unicodedata.normalize("NFC", text).lower().replace("’", "'")


def exclusion(label):
    if label.startswith(("<", "{")):
        return re.split(r"[-_=>}:\s]", label[1:].lower(), maxsplit=1)[0] or "nonlexical"
    if label.endswith("-"):
        return "cutoff"
    if not LEXICAL.fullmatch(normalize(label).rstrip(".!?")):
        return "nonlexical"
    return ""


def overlap_intervals(events, end):
    active = {}
    intervals = []
    for time, label in sorted({(row[2], row[3].lower()) for row in events}):
        for pattern, start, stop in [
            ("iver", "iver_overlap-start", "iver_overlap-end"),
            ("third", "b_third_spkr", "e_third_spkr"),
        ]:
            if start in label:
                active.setdefault(pattern, time)
            if stop in label:
                intervals.append((active.pop(pattern, 0.0), time))
    intervals.extend((start, end) for start in active.values())
    return sorted((a, b) for a, b in intervals if b > a)


def phrase_starts(transcript, rows):
    """Transfer phrase line starts only through exact token matches."""
    lines = decode(transcript).splitlines()
    transcript_words = []
    for line in lines:
        if re.match(r"^\s*(filename|date transcribed|transcriber|length|words|time)\s*:", line, re.I):
            continue
        line = re.sub(r"<[^>]*>|\{[^}]*\}", " ", line)
        words = LEXICAL.findall(normalize(line))
        transcript_words.extend((word, i == 0) for i, word in enumerate(words))
    lexical_rows = [row for row in rows if row["word"]]
    matches = SequenceMatcher(
        None, [row["word"] for row in lexical_rows],
        [word for word, _ in transcript_words], autojunk=False,
    ).get_matching_blocks()
    starts = set()
    for left, right, size in matches:
        for offset in range(size):
            if transcript_words[right + offset][1]:
                starts.add(lexical_rows[left + offset]["token_id"])
    return starts, sum(block.size for block in matches)


def read_corpus(root, gap_seconds):
    words, phones, audits = [], [], []
    for recording, files in annotation_files(root).items():
        speaker = recording[:3]
        word_labels = list(labels(*files[".words"]))
        events = word_labels + (list(labels(*files[".log"])) if ".log" in files else [])
        events.sort(key=lambda row: row[2])
        overlaps = overlap_intervals(events, max((row[2] for row in word_labels), default=0))
        rows = []
        for index, (line, start, end, label) in enumerate(word_labels):
            fields = [field.strip() for field in label.split(";")]
            raw = fields[0]
            reason = exclusion(raw)
            overlap = any(a < end and start < b for a, b in overlaps)
            word = None if reason else normalize(raw).rstrip(".!?")
            valid = end > start >= 0
            has_pos = len(fields) >= 4 or (
                len(fields) >= 2 and POS_CONTINUATION.fullmatch("; " + fields[-1]) is not None
            )
            canonical = fields[1] if len(fields) - has_pos >= 2 else None
            rows.append(dict(
                token_id=f"{recording}:{index}", speaker=speaker, recording=recording,
                interview=speaker, line=line, source=files[".words"][1], start_s=start, end_s=end,
                orthography=raw, word=word, canonical=canonical,
                surface=fields[2] if len(fields) - has_pos >= 3 else None,
                pos=fields[-1] if has_pos else None,
                word_duration_ms=(end - start) * 1000 if valid and word and not overlap else None,
                valid_interval=valid, overlap=overlap, filler=word in FILLERS,
                exclusion=reason or ("overlap" if overlap else "" if valid else "invalid_interval"),
            ))
        phrase, matched = phrase_starts(files[".txt"][0], rows) if ".txt" in files else (set(), 0)
        sequence = 0
        previous = None
        for row in rows:
            row["segment"] = None
            if row["exclusion"]:
                previous = None
                continue
            if (previous is None or row["token_id"] in phrase
                    or previous["orthography"].endswith((".", "?", "!"))
                    or row["start_s"] - previous["end_s"] >= gap_seconds):
                sequence += 1
            row["segment"] = f"{recording}:{sequence}"
            previous = row
        words.extend(rows)
        spans = [row for row in rows if row["segment"]]
        cursor = 0
        for line, start, end, label in labels(*files[".phones"]):
            midpoint = (start + end) / 2
            while cursor < len(spans) and spans[cursor]["end_s"] <= midpoint:
                cursor += 1
            aligned = cursor < len(spans) and spans[cursor]["start_s"] <= midpoint < spans[cursor]["end_s"]
            raw_phone = label.split(";", 1)[0].strip()
            phone = raw_phone.lower().removesuffix("+1").strip()
            overlap = any(a < end and start < b for a, b in overlaps)
            phones.append(dict(
                speaker=speaker, recording=recording, line=line, source=files[".phones"][1],
                start_s=start, end_s=end, raw_label=raw_phone, phone=phone,
                duration_ms=(end - start) * 1000 if end > start >= 0 else None,
                inside_lexical=aligned, overlap=overlap,
            ))
        audits.append(dict(recording=recording, speaker=speaker, n_rows=len(rows),
                           native_transcript=".txt" in files, phrase_matches=matched,
                           pos_continuation_lines=sum(bool(POS_CONTINUATION.fullmatch(line))
                                                      for line in decode(files[".words"][0]).splitlines()),
                           lexical_labels=sum(bool(row["word"]) for row in rows),
                           phrase_boundaries=len(phrase), segments=sequence, overlap_spans=len(overlaps)))
    return pd.DataFrame(words), pd.DataFrame(phones), pd.DataFrame(audits)


def split_speakers(speakers, seed, split_index):
    order = np.random.default_rng(np.random.SeedSequence([seed, split_index])).permutation(sorted(speakers))
    if len(order) < 3:
        raise ValueError("At least three speakers are needed for disjoint train/validation/test sets.")
    holdout = max(1, round(len(order) * 0.15))
    return {str(speaker): "test" if i < holdout else "validation" if i < 2 * holdout else "train"
            for i, speaker in enumerate(order)}


def phone_mapping():
    rows = []
    for phone in sorted(CMU_PHONES | BUCKEYE_SYLLABIC):
        sources = ("buckeye", "cmudict") if phone in CMU_PHONES else ("buckeye",)
        for source in sources:
            rationale = "Buckeye manual exact segment symbol"
            if phone in {"ah", "er"}:
                rationale += "; stress distinctions pooled in proxy"
            rows.append(dict(pronunciation_source=source, canonical=phone, surface=phone,
                             ambiguous=phone in {"ah", "er"}, rationale=rationale))
    return pd.DataFrame(rows)


def duration_stats(phones, config):
    train = phones.loc[phones["split"].eq("train")].copy()
    train["qc"] = np.select([
        ~train.phone.str.fullmatch("[a-z]+").fillna(False) | train.phone.isin({"sil", "iver", "noise", "unk", "laugh", "vocnoise"}),
        train.overlap,
        ~train.inside_lexical,
        train.duration_ms.isna(),
        ~train.duration_ms.between(config["phone_min_ms"], config["phone_max_ms"]),
    ], ["nonphone", "overlap", "outside_lexical", "invalid_interval", "outlier"], default="included")
    selected = train.loc[train.qc.eq("included")]
    summary = train.groupby("phone").size().rename("n_raw").to_frame()
    summary = summary.join(pd.crosstab(train.phone, train.qc).add_prefix("n_qc_")).fillna(0)
    moments = selected.groupby("phone").duration_ms.agg(["count", "mean", "median", "std"])
    moments["trimmed_mean"] = selected.groupby("phone").duration_ms.agg(
        lambda column: column.sort_values().iloc[len(column) // 20:len(column) - len(column) // 20].mean()
    )
    summary = summary.join(moments.add_suffix("_ms").rename(columns={"count_ms": "n_included"}))
    summary["n_included"] = summary.n_included.fillna(0).astype(int)
    summary["n_speakers"] = selected.groupby("phone").speaker.nunique()
    summary["min_ms"] = config["phone_min_ms"]
    summary["max_ms"] = config["phone_max_ms"]
    summary["source_split"] = "train"
    return summary.reset_index(), train


def word_lengths(lexical, phone_stats, mapping, config):
    allowed = CMU_PHONES | BUCKEYE_SYLLABIC
    dictionary = cmudict.dict()
    native = defaultdict(Counter)
    for word, canonical in lexical.loc[lexical["split"].eq("train"), ["word", "canonical"]].itertuples(index=False):
        sequence = tuple(re.sub(r"[012]$", "", phone) for phone in (canonical or "").lower().split() if phone != "*")
        if sequence and set(sequence) <= allowed:
            native[word][sequence] += 1
    stats = phone_stats.loc[phone_stats.n_included >= config["phone_min_count"]].set_index("phone")
    correspondence = {(source, canonical): surface for source, canonical, surface
                      in mapping[["pronunciation_source", "canonical", "surface"]].itertuples(index=False)}
    actual = lexical.loc[lexical["split"].eq("test")].groupby("word").word_duration_ms.agg(["count", "mean", "median"])
    rows = []
    for word in sorted(lexical.word.unique()):
        if native[word]:
            variants = sorted(native[word], key=lambda seq: (-native[word][seq], seq))
            source = "buckeye"
        else:
            variants = [tuple(re.sub(r"[012]$", "", phone.lower()) for phone in seq)
                        for seq in dictionary.get(word, [])]
            source = "cmudict" if variants else "missing"
        sequence = variants[0] if variants else ()
        mapped = [correspondence.get((source, phone)) for phone in sequence]
        missing = [phone for phone, surface in zip(sequence, mapped) if surface not in stats.index]
        covered = bool(sequence) and not missing
        rows.append(dict(word=word, letters=len(word), phonemes=len(sequence) if sequence else None,
                         pronunciation_source=source, pronunciation=" ".join(sequence), n_pronunciations=len(variants),
                         alternatives=" | ".join(" ".join(seq) for seq in variants[1:]),
                         unmapped_or_sparse=" ".join(missing), duration_covered=covered,
                         duration_sum_ms=stats.loc[mapped, "mean_ms"].sum() if covered else None,
                         duration_trimmed_sum_ms=stats.loc[mapped, "trimmed_mean_ms"].sum() if covered else None))
    return pd.DataFrame(rows).join(
        actual.rename(columns={"mean": "actual_duration_ms", "median": "actual_median_ms", "count": "n_actual"}),
        on="word",
    )
