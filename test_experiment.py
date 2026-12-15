"""Tests using generated label files and short numerical fixtures."""

from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch

from buckeye_data import duration_stats, phone_mapping, read_corpus, split_speakers, word_lengths
from evaluation import alpha, objectives, solve_uid, weighted_mse, word_variance
from language_models import BOS, KneserNey, UNK, aligned_tokens, score_gpt2, shifted_logits


class TestLabels(unittest.TestCase):
    def test_native_nested_zip_and_durations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = BytesIO()
            with ZipFile(nested, "w") as archive:
                archive.writestr("s0101a.words", """type 0
#
0.10 122 cat; k ae t; k ae t; NN
0.20 122 <IVER>
; null
0.35 122 okay; ow k ey; ow k ey
; JJ
0.50 122 cat; k ae t; k ae t; NN
""")
                archive.writestr("s0101a.phones", """type 0
#
0.025 122 k
0.075 122 ae
0.100 122 t
0.200 122 IVER
0.250 122 ow
0.280 122 k
0.350 122 ey
0.400 122 k
0.450 122 ae
0.500 122 t
""")
                archive.writestr("s0101a.txt", "cat <IVER>\nokay\ncat\n")
            with ZipFile(root / "s01.zip", "w") as archive:
                archive.writestr("s01/s0101a.zip", nested.getvalue())
            words, phones, recordings = read_corpus(root, .5)
        self.assertEqual(len(recordings), 1)
        self.assertEqual(recordings.pos_continuation_lines.iloc[0], 2)
        self.assertEqual(words.pos.iloc[2], "JJ")
        self.assertEqual(words.exclusion.tolist(), ["", "iver", "", ""])
        self.assertEqual(words.segment.dropna().nunique(), 3)
        np.testing.assert_allclose(words.word_duration_ms.dropna(), [100, 150, 150])
        cfg = dict(phone_min_ms=5, phone_max_ms=300, phone_min_count=1)
        phones["split"] = "train"
        stats, qc = duration_stats(phones, cfg)
        self.assertEqual((qc.qc == "included").sum(), 9)
        words["split"] = ["train", "train", "train", "test"]
        mapped = word_lengths(words[words.segment.notna()], stats, phone_mapping(), cfg).set_index("word")
        self.assertEqual(mapped.loc["cat", "pronunciation_source"], "buckeye")
        self.assertEqual(mapped.loc["cat", "phonemes"], 3)
        self.assertAlmostEqual(mapped.loc["cat", "duration_sum_ms"], 122.5)
        self.assertAlmostEqual(mapped.loc["cat", "actual_duration_ms"], 150.0)

    def test_speaker_partitions(self):
        speakers = [f"s{i:02}" for i in range(1, 41)]
        assignment = split_speakers(speakers, 42, 0)
        self.assertEqual(pd.Series(assignment).value_counts().to_dict(), {"train": 28, "test": 6, "validation": 6})
        self.assertEqual(assignment, split_speakers(reversed(speakers), 42, 0))
        self.assertNotEqual(assignment, split_speakers(speakers, 42, 1))


class TestLanguageModels(unittest.TestCase):
    def test_normalized_word_probabilities(self):
        for order in range(2, 5):
            lm = KneserNey([["the", "cat"], ["the", "dog"], ["a", "cat"]], order)
            history = [BOS] * (order - 1)
            self.assertAlmostEqual(sum(lm.probability(w, history) for w in lm.vocab), 1)
            self.assertEqual(lm.encode("fish"), UNK)
            self.assertTrue(np.isfinite(lm.score(["fish"])[0][0]))

    def test_shifted_logits(self):
        logits = torch.tensor([[[0., 2., 1.], [3., 0., 0.], [20., 0., 0.]]])
        labels = torch.tensor([[2, 1, 0]])
        expected = np.array([
            -np.log2(np.exp(2) / (1 + np.exp(2) + np.e)),
            -np.log2(np.exp(3) / (2 + np.exp(3))),
        ])
        np.testing.assert_allclose(shifted_logits(logits, labels).numpy()[0], expected, rtol=1e-6)

    @unittest.skipUnless(Path("models/distilgpt2").is_dir(), "Optional cached DistilGPT2 smoke test")
    def test_gpt2_manual_windows_and_unicode(self):
        import yaml
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config = yaml.safe_load(Path("config.yaml").read_text())
        folder = Path("models/distilgpt2") / config["revision"]
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True).eval()
        words = ["hello", "naïve", "world", "can't", "unbelievably"]
        ids, owners = aligned_tokens(tokenizer, words)
        config["model_context"] = 3
        actual, counts = score_gpt2([("example", words)], config)
        expected = np.zeros(len(words))
        with torch.inference_mode():
            for i, (token, owner) in enumerate(zip(ids, owners, strict=True)):
                previous = ([tokenizer.eos_token_id] + ids[:i])[-3:]
                logits = model(torch.tensor([previous])).logits[0, -1]
                expected[owner] -= torch.log_softmax(logits, dim=-1)[token].item() / np.log(2)
        np.testing.assert_allclose(actual["example"], expected, atol=1e-4)
        self.assertEqual(sum(counts["example"]), len(ids))


class TestObjectives(unittest.TestCase):
    def test_uid_and_scale_equivalences(self):
        observations = [[1., 2., 3.], [2., 2.], [3., 6., 9., 10.]]
        frame = pd.DataFrame({
            "n_w": [len(row) for row in observations], "train_count": [10, 17, 4],
            "mu": [np.mean(row) for row in observations], "m": [np.mean(np.square(row)) for row in observations],
        })
        out, diagnostics = objectives(frame, 1.)
        p, mu, m = out.p_w.to_numpy(), out.mu.to_numpy(), out.m.to_numpy()
        budget = p @ mu
        objective = lambda lengths: word_variance(p, mu, m-mu**2, lengths)
        fitted = minimize(objective, mu, bounds=[(.01, None)] * len(mu),
                          constraints=[{"type": "eq", "fun": lambda length: p @ length - budget}],
                          method="SLSQP", options={"ftol": 1e-12})
        self.assertTrue(fitted.success)
        self.assertAlmostEqual(diagnostics["E_objective"], fitted.fun, places=9)
        self.assertAlmostEqual(diagnostics["E_throughput"], 1.)
        self.assertAlmostEqual(diagnostics["I_throughput"], 1.)
        rates = [s / length for values, length in zip(observations, out.E_uid) for s in values]
        self.assertAlmostEqual(diagnostics["E_objective"], np.var(rates))
        np.testing.assert_allclose(solve_uid(p, mu, m, 2.)[0] * 2, out.E_uid)
        np.testing.assert_allclose(solve_uid(p, mu, mu**2, 1.)[0], mu)
        observed_lengths = np.array([2., 7., 4.])
        base = out.G_pimentel_symbol.to_numpy()
        for column in ("H_independent_R_symbol_times_Rbar", "I_uid_symbol"):
            values = out[column].to_numpy()
            np.testing.assert_array_equal(np.argsort(base), np.argsort(values))
            self.assertAlmostEqual(weighted_mse(base, observed_lengths, p, alpha(base, observed_lengths, p)),
                                   weighted_mse(values, observed_lengths, p, alpha(values, observed_lengths, p)))


if __name__ == "__main__":
    unittest.main()
