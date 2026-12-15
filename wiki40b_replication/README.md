# Pimentel English replication on RunPod

The H100 workspace is `/workspace/pimentel-english`. It holds the pinned data, training environment, and outputs. This folder is the local copy of the replication pipeline.

| Component | Setting |
|---|---|
| Dataset | Google Wiki40B English at Hugging Face revision `06bfe584d8193cf58f79c6354ecc2a2b94a7deea`, with 2,926,536 training articles, 163,597 validation articles, and 162,274 test articles |
| Documents | Released Wiki40B document-mode marker removal and whitespace normalization, applied to Hugging Face Parquet in shard order |
| Tokenization | SentencePiece UnigramLM with a 32,000-piece vocabulary and character coverage of 1.0. The paper specifies UnigramLM and the released Makefile defaults to BPE |
| Transformer | `transformer_lm` from Pimentel’s Fairseq fork at `22a4713a0d4780a79251263bfc92e19001e11aee`. Six decoder layers, hidden size 512, eight heads, FFN width 2,048, tied input and output embeddings, and maximum context 512 |
| Training | Fairseq FP16, seed 7, 32,768 tokens per update, Adam betas 0.9 and 0.98, dropout 0.1, weight decay 0.01, peak learning rate 0.0005, inverse-square-root schedule, 4,000 warmup updates, 100,000-update cap, and validation patience of three |
| Scoring | Released Fairseq 512-token inputs with 256 carried context tokens. The streaming evaluator uses the released loader, loss, and word boundaries. Its recovered word-surprisal moments matched the released evaluator in the smoke test |
| N-gram | Case-preserving KenLM word trigram with interpolated modified Kneser–Ney on the full training split |
| Original comparison | Alphabetic English types ranked by training frequency, up to 25,000 scored types, case-sensitive character counts, and both WMSE and the released analysis’s root-WMSE |
| Extensions | RMS surprisal, full-variance UID, phoneme counts from CMUDict with g2p-en fallback, and duration sums for canonical pronunciations |

The authors used TensorFlow Datasets. This run uses the requested Hugging Face representation and retains its shard order. The authors’ exact article order, learned tokenizer, and English checkpoint are unavailable for byte-level verification. Recovery saves every 1,000 updates preserve the released validation and model-selection cadence. SentencePiece’s released default 4,192-byte line limit applied during tokenizer fitting. Every official training document enters the language-model pipeline.

The supplied figure shows 12 phones. The figure-only outcome sums durations for complete pronunciations covered by those 12 entries. A separate sensitivity outcome uses the figure values first and fills the remaining phone values with the earlier Buckeye training-speaker means. The pronunciation table records each source and coverage.

## RunPod outputs

- `source_manifest.json` records every shard’s path, size, and verified SHA-256 digest. `raw_manifest.json` records the processed article counts.
- `split_audit.json` records the ordered article-ID digests and the verified zero overlap in Wikidata IDs across all three splits.
- `logs/preprocessing.log`, `logs/training.log`, and `logs/ngram.log` show stage status.
- `checkpoints/checkpoint_best.pt` is selected by validation loss.
- `results/REPORT.md`, `results/metrics.csv`, and `results/pronunciations.csv` are generated after both models are scored. `logs/replication.ok` marks completed analysis.

## Reproduction

The shell scripts expect the root at `/workspace/pimentel-english`. The analysis also uses the existing project’s `evaluation.py` copied to that root. The smoke test uses synthetic inputs. The full trainer waits for both the smoke test and all encoded data, while KenLM can build from the normalized text as soon as it is ready.

```bash
cd /workspace/pimentel-english
mkdir -p logs
python download_wiki40b.py
bash setup_fairseq.sh
bash setup_kenlm.sh
bash setup_nltk.sh
bash run_transformer.sh smoke
bash run_preprocessing.sh
bash run_ngram.sh
bash run_analysis.sh frequencies
bash run_analysis.sh ngram
bash run_transformer.sh full
bash run_analysis.sh final
```

[Paper](https://aclanthology.org/2023.emnlp-main.137/) · [Released training code](https://github.com/tpimentelms/fairseq-lm-train-and-eval) · [Released analysis code](https://github.com/tpimentelms/optimality-of-word-lengths) · [Wiki40B](https://huggingface.co/datasets/google/wiki40b)
