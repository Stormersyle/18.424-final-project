"""Speaker-disjoint word n-grams and complete-word GPT-2 BPE scoring."""

from bisect import bisect_right
from collections import Counter, defaultdict
from math import log2
from pathlib import Path

import numpy as np
import pandas as pd


BOS, EOS, UNK = "<s>", "</s>", "<unk>"


def counts_by_history(counts):
    totals = defaultdict(Counter)
    for ngram, count in counts.items():
        totals[ngram[:-1]][ngram[-1]] = count
    return totals


def count_discounts(counts):
    """Chen–Goodman count-of-counts discounts, with single-D fallback."""
    count_of_counts = Counter(counts.values())
    n1, n2, n3, n4 = (count_of_counts[n] for n in range(1, 5))
    if not n1 or not n2:
        return (0.75,) * 3
    y = n1 / (n1 + 2 * n2)
    values = [1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3 if n3 else y]
    return tuple(d if 0 < d < i + 1 else y for i, d in enumerate(values))


class KneserNey:
    def __init__(self, sentences, order):
        self.order = order
        word_counts = Counter(word for sentence in sentences for word in sentence)
        self.known = {word for word, count in word_counts.items() if count > 1}
        self.vocab = sorted(self.known | {UNK, EOS})
        full = [Counter() for _ in range(order + 1)]
        for sentence in sentences:
            seq = [BOS] * (order - 1) + [self.encode(word) for word in sentence] + [EOS]
            for i in range(order - 1, len(seq)):
                for size in range(1, order + 1):
                    full[size][tuple(seq[i - size + 1:i + 1])] += 1
        self.tables = {}
        self.discounts = {}
        for size in range(1, order + 1):
            counts = full[size] if size == order else Counter(ngram[1:] for ngram in full[size + 1])
            table = counts_by_history(counts)
            if size == 1:
                self.base = table[()]
                self.base_total = self.base.total() + 0.1 * len(self.vocab)
                continue
            d = count_discounts(counts)
            self.discounts[size] = d
            self.tables[size] = {
                context: (outcomes, outcomes.total(), sum(d[min(count, 3) - 1] for count in outcomes.values()))
                for context, outcomes in table.items()
            }
        self.audit_mass()

    def encode(self, word):
        return word if word in self.known else UNK

    def probability(self, word, history):
        p = (self.base[word] + 0.1) / self.base_total
        for size in range(2, self.order + 1):
            entry = self.tables[size].get(tuple(history[-(size - 1):]))
            if entry is None:
                continue
            outcomes, total, discounted_mass = entry
            count = outcomes[word]
            increment = (count - self.discounts[size][min(count, 3) - 1]) if count else 0
            p = (increment + discounted_mass * p) / total
        return p

    def audit_mass(self):
        histories = [tuple([BOS] * (self.order - 1)), tuple([UNK] * (self.order - 1))]
        contexts = self.tables[self.order]
        histories.extend(list(contexts)[:4])
        for history in histories:
            total = sum(self.probability(word, history) for word in self.vocab)
            if not np.isclose(total, 1, rtol=0, atol=1e-10):
                raise ValueError(f"{self.order}-gram mass is {total} at {history}")

    def score(self, sentence):
        history = [BOS] * (self.order - 1)
        result = []
        for raw in sentence:
            word = self.encode(raw)
            probability = self.probability(word, history)
            seen = word in self.tables[self.order].get(tuple(history), ({}, 0, 0))[0]
            result.append((-log2(probability), word == UNK, seen))
            history = (history + [word])[1:]
        return result


def aligned_tokens(tokenizer, words, *, include_offsets=False):
    """Map both token offsets and the reconstructed byte stream to words."""
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    text = " ".join(words)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    byte_decoder = {char: byte for byte, char in bytes_to_unicode().items()}
    pieces = [bytes(byte_decoder[char] for char in token) for token in tokenizer.convert_ids_to_tokens(ids)]
    if b"".join(pieces) != text.encode("utf-8"):
        raise ValueError("GPT-2 byte reconstruction differs from the scored transcript.")
    byte_ends, char_ends = [], []
    for i, word in enumerate(words):
        byte_ends.append((byte_ends[-1] + 1 if i else 0) + len(word.encode("utf-8")))
        char_ends.append((char_ends[-1] + 1 if i else 0) + len(word))
    index = 0
    owners = []
    for piece, (left, right) in zip(pieces, offsets, strict=True):
        owner = bisect_right(byte_ends, index)
        next_index = index + len(piece)
        if next_index > byte_ends[owner] or right > char_ends[owner]:
            raise ValueError("GPT-2 token crosses a word boundary.")
        char_begin = char_ends[owner - 1] if owner else 0
        if not char_begin <= left < right <= char_ends[owner]:
            raise ValueError("GPT-2 offsets disagree with byte-level word assignment.")
        owners.append(owner)
        index = next_index
    if set(owners) != set(range(len(words))):
        raise ValueError("An observed word has no GPT-2 subword tokens.")
    return (ids, owners, offsets) if include_offsets else (ids, owners)


def shifted_logits(logits, observed_ids):
    """Logit index t predicts the observed token at t+1."""
    import torch

    return torch.nn.functional.cross_entropy(
        logits[..., :-1, :].float().transpose(-1, -2), observed_ids[..., 1:],
        reduction="none",
    ) / np.log(2)


def score_gpt2(segments, config, *, include_alignment=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path("models/distilgpt2") / config["revision"]
    model_source = str(path) if (path / "model.safetensors").exists() else config["model_id"]
    options = {"local_files_only": True} if path.as_posix() == model_source else {"revision": config["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(model_source, use_fast=True, **options)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_source, use_safetensors=True, **options).to(device).eval()
    context = config["model_context"]
    if not 1 <= context <= model.config.n_positions:
        raise ValueError(f"Invalid model context size {context}")
    eos = tokenizer.eos_token_id
    # Group by powers of two to keep padding and peak logits memory bounded.
    jobs = defaultdict(list)
    scores, counts, alignments = {}, {}, {}
    for key, words in segments:
        ids, owners, offsets = aligned_tokens(tokenizer, words, include_offsets=True)
        counts[key] = np.bincount(owners, minlength=len(words))
        if include_alignment:
            word_ids, word_offsets = [[] for _ in words], [[] for _ in words]
            for token, owner, offset in zip(ids, owners, offsets, strict=True):
                word_ids[owner].append(token)
                word_offsets[owner].append(list(offset))
            alignments[key] = (word_ids, word_offsets)
        scores[key] = np.zeros(len(words))
        regular = min(len(ids), context)
        length_bucket = 1 << (regular - 1).bit_length()
        jobs[length_bucket].append((key, [eos] + ids[:regular - 1], ids[:regular], owners[:regular]))
        for i in range(context, len(ids)):
            jobs[context].append((key, ids[i - context:i], [ids[i]], [owners[i]]))
    with torch.inference_mode():
        for bucket, items in sorted(jobs.items()):
            batch_size = max(1, min(64, 4096 // bucket))
            for j in range(0, len(items), batch_size):
                batch = items[j:j + batch_size]
                width = max(len(prefix) for _, prefix, _, _ in batch)
                inputs = torch.tensor([prefix + [eos] * (width - len(prefix)) for _, prefix, _, _ in batch], device=device)
                hidden = model.transformer(input_ids=inputs, use_cache=False).last_hidden_state
                selected = torch.cat([
                    hidden[i, len(prefix) - len(targets):len(prefix)] for i, (_, prefix, targets, _) in enumerate(batch)
                ])
                targets = torch.tensor([target for _, _, tokens, _ in batch for target in tokens], device=device)
                pieces = []
                for offset in range(0, len(targets), 512):
                    logits = model.lm_head(selected[offset:offset + 512]).float()
                    nll = torch.nn.functional.cross_entropy(logits, targets[offset:offset + 512], reduction="none")
                    pieces.append(nll.cpu().numpy() / np.log(2))
                losses = np.concatenate(pieces)
                offset = 0
                for key, _, targets, owners in batch:
                    size = len(targets)
                    np.add.at(scores[key], owners, losses[offset:offset + size])
                    offset += size
    return (scores, counts, alignments) if include_alignment else (scores, counts)


def score_occurrences(lexical, config):
    test = list(lexical.loc[lexical["split"].eq("test")].groupby("segment", sort=False))
    train = [list(group.word) for _, group in lexical.loc[lexical["split"].eq("train")].groupby("segment", sort=False)]
    frames = []
    diagnostics = []
    fields = ["token_id", "word", "speaker", "recording", "segment", "split"]
    for order in (2, 3, 4):
        lm = KneserNey(train, order)
        for _, group in test:
            frame = group[fields].copy()
            frame[["s_bits", "oov", "seen_ngram"]] = pd.DataFrame(
                lm.score(group.word), index=frame.index, columns=["s_bits", "oov", "seen_ngram"]
            )
            frames.append(frame.assign(lm_id=f"{order}gram", n_subwords=None))
        diagnostics.append(dict(lm_id=f"{order}gram", discounts=lm.discounts, vocabulary=len(lm.vocab)))
    test_rows = lexical.loc[lexical["split"].eq("test")]
    scores, counts, alignments = score_gpt2(
        [(key, list(group.word)) for key, group in test], config, include_alignment=True,
    )
    for key, group in test:
        ids, offsets = alignments[key]
        frames.append(group[fields].assign(
            lm_id="distilgpt2", s_bits=scores[key], oov=None, seen_ngram=None, n_subwords=counts[key],
            bpe_token_ids=ids, bpe_segment_character_offsets=offsets,
        ))
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated(["lm_id", "token_id"]).any() or not np.all(np.isfinite(frame.s_bits) & (frame.s_bits > 0)):
        raise ValueError("Invalid or duplicate contextual surprisals.")
    frame[["oov", "seen_ngram"]] = frame[["oov", "seen_ngram"]].astype("boolean")
    coverage = frame.groupby("lm_id").agg(
        n_scored=("s_bits", "size"), mean_bits=("s_bits", "mean"),
        oov_fraction=("oov", "mean"), seen_ngram_fraction=("seen_ngram", "mean"),
    )
    coverage["coverage"] = coverage.n_scored / len(test_rows)
    coverage["perplexity"] = np.exp2(coverage.mean_bits)
    return frame, coverage, diagnostics
