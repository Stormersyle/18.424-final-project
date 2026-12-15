"""Stream word-surprisal moments from the released evaluator or a KenLM model."""

import argparse
from collections import defaultdict
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd


SPECIAL = ("<unk>", "<s>", "</s>", "<pad>")
LOG2 = math.log(2)


class Moments:
    def __init__(self):
        self.words = defaultdict(lambda: [0, 0.0, 0.0, 0])
        self.eval_tokens = 0
        self.eval_bits = 0.0

    def add(self, word, bits, is_oov=False):
        if word and not any(marker in word for marker in SPECIAL):
            row = self.words[word]
            row[0] += 1
            row[1] += bits
            row[2] += bits * bits
            row[3] += is_oov

    def save(self, output, model, metadata):
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame.from_dict(self.words, orient="index", columns=["n_w", "sum_bits", "sum_squared_bits", "n_oov"])
        table.index.name = "word"
        table["mu"] = table.sum_bits / table.n_w
        table["m"] = table.sum_squared_bits / table.n_w
        temporary = path.with_suffix(".part")
        table.reset_index().to_parquet(temporary, index=False)
        temporary.replace(path)
        stats = dict(
            model=model, model_tokens=self.eval_tokens, model_surprisal_bits=self.eval_bits,
            word_types=len(table), word_tokens=int(table.n_w.sum()), oov_word_tokens=int(table.n_oov.sum()),
            mean_word_bits=table.sum_bits.sum() / table.n_w.sum(), **metadata,
        )
        path.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
        print(json.dumps(stats, indent=2), flush=True)


class WordAssembler:
    def __init__(self, symbols, moments):
        self.moments = moments
        self.starts = np.array([symbol.startswith("▁") or symbol in SPECIAL for symbol in symbols])
        self.text = [piece.removeprefix("▁") for piece in symbols]
        self.pending = ""
        self.score = 0.0

    def consume(self, tokens, losses):
        begins = np.flatnonzero(self.starts[tokens])
        if len(begins) == 0:
            self.pending += "".join(self.text[token] for token in tokens)
            self.score += losses.sum()
            return
        head = begins[0]
        self.moments.add(self.pending + "".join(self.text[token] for token in tokens[:head]), self.score + losses[:head].sum())
        totals = np.add.reduceat(losses, begins)
        ends = np.r_[begins[1:], len(tokens)]
        for a, b, score in zip(begins[:-1], ends[:-1], totals[:-1], strict=True):
            word = self.text[tokens[a]] if b == a + 1 else "".join(self.text[token] for token in tokens[a:b])
            self.moments.add(word, score)
        self.pending = "".join(self.text[token] for token in tokens[begins[-1]:])
        self.score = totals[-1]

    def close(self):
        self.moments.add(self.pending, self.score)


def fairseq_eval(models, source_dictionary, batch_iterator, post_process, target_dictionary,
                 softmax_batch, results_path, device=None):
    import torch
    from fairseq import utils
    from tqdm import tqdm

    assert len(models) == 1 and post_process in {"unigramlm", "bpe"}
    model = models[0]
    model.eval()
    device = device or next(model.parameters()).device
    stats = Moments()
    assembler = WordAssembler(source_dictionary.symbols, stats)
    expected_sample = 0
    with torch.inference_mode():
        for sample in tqdm(batch_iterator, desc="Scoring released 512/256 windows", mininterval=10):
            if not sample or "net_input" not in sample:
                continue
            target_cpu = sample["target"]
            ids = sample["id"].numpy()
            if not np.array_equal(ids, np.arange(expected_sample, expected_sample + len(ids))):
                raise ValueError(f"Evaluation blocks are out of order near block {expected_sample}.")
            expected_sample += len(ids)
            mask = target_cpu.ne(target_dictionary.pad()).flatten().numpy()
            sample = utils.move_to_cuda(sample, device=device) if device.type == "cuda" else sample
            output = model(**sample["net_input"])
            log_probs = model.get_normalized_probs(output, log_probs=True, sample=sample)
            scores = -log_probs.gather(-1, sample["target"].unsqueeze(-1)).squeeze(-1).float().cpu().numpy()
            losses = scores.ravel()[mask].astype(np.float64) / LOG2
            tokens = target_cpu.flatten().numpy()[mask]
            if not np.isfinite(losses).all():
                raise ValueError("Nonfinite held-out token surprisal.")
            assembler.consume(tokens, losses)
            stats.eval_tokens += len(tokens)
            stats.eval_bits += losses.sum()
    assembler.close()
    stats.save(results_path, "fairseq_unigramlm", dict(context_window=256, max_tokens_per_input=512))
    bits = stats.eval_bits / stats.eval_tokens
    return {"loss": bits, "perplexity": 2**bits}


def ngram_eval(model_path, raw, output):
    import kenlm
    from tqdm import tqdm

    model = kenlm.Model(str(model_path))
    stats = Moments()
    with Path(raw).open(encoding="utf-8") as handle:
        for line in tqdm(handle, desc="Scoring KenLM 3-gram test documents", mininterval=10):
            tokens = line.split()
            iterator = iter(model.full_scores(line.rstrip("\n"), bos=True, eos=True))
            for word in tokens:
                value, _, is_oov = next(iterator)
                bits = -value * math.log2(10)
                stats.add(word, bits, is_oov)
                stats.eval_tokens += 1
                stats.eval_bits += bits
            final, _, _ = next(iterator)
            if next(iterator, None) is not None:
                raise ValueError("KenLM score count failed to match the test document.")
            stats.eval_tokens += 1
            stats.eval_bits -= final * math.log2(10)
    stats.save(output, f"kenlm_{model.order}gram_mkn", {})


if __name__ == "__main__":
    if sys.argv[1] == "fairseq":
        sys.argv.pop(1)
        upstream = Path("reference/pimentel-training/src/h02_learn/eval_lm.py")
        spec = importlib.util.spec_from_file_location("released_eval", upstream)
        released = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(released)
        released.eval_lm = fairseq_eval
        released.cli_main()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("mode", choices=["ngram"])
        parser.add_argument("--model", required=True)
        parser.add_argument("--raw", required=True)
        parser.add_argument("--output", required=True)
        options = parser.parse_args()
        ngram_eval(options.model, options.raw, options.output)
