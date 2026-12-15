"""Causal CBOW and skip-gram language models with normalized adaptive softmax."""

import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn


BOS_EOS = 0
UNK = 1
BITS = math.log(2)


class ShallowLM(nn.Module):
    def __init__(self, vocabulary_size, width=96):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, width)
        nn.init.normal_(self.embedding.weight, std=0.1)
        cutoffs = [k for k in (512, 4096) if k < vocabulary_size]
        self.output = nn.AdaptiveLogSoftmaxWithLoss(width, vocabulary_size, cutoffs, div_value=2.) if cutoffs else None
        if self.output is None:
            self.linear = nn.Linear(width, vocabulary_size)

    def log_prob(self, features, target):
        if self.output is not None:
            return self.output(features, target).output
        return self.linear(features).log_softmax(-1).gather(1, target[:, None]).squeeze(1)

    def contextual_log_prob(self, previous, older, targets, kind, training):
        recent = self.embedding(previous)
        context = self.embedding(older)
        two = older.ne(BOS_EOS)
        if kind == "cbow":
            features = torch.where(two[:, None], (recent + context) * .5, recent)
            return self.log_prob(features, targets)
        if kind != "skipgram":
            raise ValueError(f"Unknown architecture {kind}")
        immediate = self.log_prob(recent, targets)
        if training:
            spaced = self.log_prob(context[two], targets[two])
            return torch.cat((immediate, spaced))
        spaced = self.log_prob(context, targets)
        return torch.where(two, torch.logaddexp(immediate, spaced) - BITS, immediate)


def contexts(sequence, start, stop, device):
    previous_start = max(0, start - 2)
    window = np.array(sequence[previous_start:stop], dtype=np.int64)
    if start < 2:
        window = np.pad(window, (2 - start, 0))
    items = torch.from_numpy(window).to(device, non_blocking=False)
    previous = items[1:-1]
    older = torch.where(previous == BOS_EOS, BOS_EOS, items[:-2])
    return previous, older, items[2:]


def read_encoded(path):
    if path.stat().st_size % 2:
        raise ValueError(f"Invalid encoded token file {path}")
    return np.memmap(path, dtype="<u2", mode="r")


def save_model(path, model, optimizer, epoch, offset, updates, training_config):
    temporary = path.with_suffix(".part")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                    offset=offset, updates=updates, config=training_config), temporary)
    temporary.replace(path)


def train(model, kind, train_tokens, checkpoint, epochs, batch_size, seed, device):
    settings = dict(architecture=kind, epochs=epochs, batch_size=batch_size, seed=seed, words=len(train_tokens))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001, fused=device.type == "cuda")
    blocks = math.ceil(len(train_tokens) / batch_size)
    epoch_begin = offset = updates = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["config"] != settings:
            raise ValueError(f"Checkpoint configuration differs: {checkpoint}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch_begin, offset, updates = state["epoch"], state["offset"], state["updates"]
    start_time = time.monotonic()
    last_log = start_time
    observed = 0
    for epoch in range(epoch_begin, epochs):
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        order = rng.permutation(blocks)
        model.train()
        for step in range(offset if epoch == epoch_begin else 0, blocks):
            start = int(order[step]) * batch_size
            stop = min(len(train_tokens), start + batch_size)
            previous, older, targets = contexts(train_tokens, start, stop, device)
            progress = updates / (blocks * epochs)
            optimizer.param_groups[0]["lr"] = .0004 + .0036 * (1 - progress)
            optimizer.zero_grad(set_to_none=True)
            log_prob = model.contextual_log_prob(previous, older, targets, kind, training=True)
            loss = -log_prob.mean()
            loss.backward()
            optimizer.step()
            updates += 1
            observed += stop - start
            if updates % 250 == 0 or (epoch == 0 and step == 0) or step + 1 == blocks:
                current = time.monotonic()
                value = loss.item()
                if not math.isfinite(value):
                    raise ValueError(f"{kind} loss is nonfinite at update {updates}")
                print(f"{kind}: epoch {epoch+1}/{epochs}, update {updates:,}/{blocks*epochs:,}, "
                      f"loss {value/BITS:.3f} bits, {observed / max(current-last_log, .001):,.0f} tokens/s", flush=True)
                last_log = current
                observed = 0
            if updates % 2000 == 0 and step + 1 < blocks:
                save_model(checkpoint, model, optimizer, epoch, step + 1, updates, settings)
        save_model(checkpoint, model, optimizer, epoch + 1, 0, updates, settings)


def score(model, kind, train_vocab, tokens, type_ids, type_words, batch_size, output, device):
    counts = np.zeros(len(type_words) + 1, dtype=np.int64)
    sums = np.zeros(len(type_words) + 1, dtype=np.float64)
    squares = np.zeros(len(type_words) + 1, dtype=np.float64)
    n_lexical = n_oov = 0
    total_bits = 0.
    started = time.monotonic()
    model.eval()
    if len(tokens) != len(type_ids):
        raise ValueError("Held-out indices and word IDs are misaligned.")
    with torch.inference_mode():
        for start in range(0, len(tokens), batch_size):
            stop = min(len(tokens), start + batch_size)
            previous, older, targets = contexts(tokens, start, stop, device)
            losses = (-model.contextual_log_prob(previous, older, targets, kind, training=False) / BITS).cpu().numpy()
            if not np.isfinite(losses).all() or np.any(losses < 0):
                raise ValueError(f"Invalid surprisal at held-out offset {start}")
            current_ids = type_ids[start:stop].astype(np.int64)
            np.add.at(counts, current_ids, 1)
            np.add.at(sums, current_ids, losses)
            np.add.at(squares, current_ids, losses.astype(np.float64)**2)
            lexical = tokens[start:stop] != BOS_EOS
            n_lexical += int(lexical.sum())
            n_oov += int((tokens[start:stop] == UNK).sum())
            total_bits += losses[lexical].astype(np.float64).sum()
            if start and start // batch_size % 400 == 0:
                print(f"{kind} scoring: {stop:,}/{len(tokens):,} tokens in {time.monotonic()-started:.0f}s", flush=True)
    table = pd.DataFrame(dict(word=type_words, n_w=counts[1:], score_sum=sums[1:], square_sum=squares[1:]))
    table = table.loc[table.n_w.gt(0)].copy()
    table["mu"] = table.score_sum / table.n_w
    table["m"] = table.square_sum / table.n_w
    table["target_oov"] = ~table.word.isin(train_vocab)
    temporary = output.with_suffix(".part")
    table.to_parquet(temporary, index=False)
    temporary.replace(output)
    details = dict(model=kind, scored_lexical_tokens=n_lexical, oov_tokens=n_oov,
                   lexical_mean_bits=total_bits/n_lexical, scored_candidate_types=len(table),
                   candidate_types_in_training_vocab=int((~table.target_oov).sum()))
    output.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    print(details, flush=True)


def fit_from_files(root, epochs, batch_size, seed=42, width=96):
    metadata = json.loads((root / "encoding.json").read_text())
    train_vocab = (root / "vocabulary.txt").read_text(encoding="utf-8").splitlines()
    type_words = (root / "eval_types.txt").read_text(encoding="utf-8").splitlines()
    train_tokens = read_encoded(root / "train.bin")
    test_tokens = read_encoded(root / "test.bin")
    type_ids = np.memmap(root / "test_types.bin", dtype="<u2", mode="r")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    assert len(train_tokens) == metadata["train_tokens"] and len(test_tokens) == metadata["test_tokens"]
    for kind in ("cbow", "skipgram"):
        output = root / f"{kind}.parquet"
        if output.exists() and output.with_suffix(".json").exists():
            continue
        torch.manual_seed(seed)
        model = ShallowLM(len(train_vocab)+2, width=width).to(device)
        train(model, kind, train_tokens, root / f"{kind}.pt", epochs, batch_size, seed, device)
        score(model, kind, train_vocab, test_tokens, type_ids, type_words, batch_size, output, device)
