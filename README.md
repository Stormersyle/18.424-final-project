# What determines word lengths?

18.424 final project comparing five relative word-length predictors on the second release of the Buckeye Corpus of Conversational Speech.

## Run on RunPod

From `/workspace/buckeye-optimality`, activate the project environment and run the experiment.

```bash
source .venv/bin/activate
python run_experiment.py
```

For a new pod, use Python 3.12 and the pod's CUDA-enabled PyTorch. Create the virtual environment with `python -m venv --system-site-packages .venv` and install `requirements.txt`. Put the original licensed speaker archives `s01.zip` through `s40.zip` in `corpus/`. The pipeline can also read extracted annotation tiers and does not load audio. Keep the corpus and transcript-derived Parquet files in the licensed workspace. The model files are about 340 MB and the speaker archives are about 3 GB. A CUDA GPU is recommended for transformer inference.

`run_experiment.py` uses the pinned Hugging Face revision. It looks for an offline snapshot in `models/distilgpt2/<revision>/` and otherwise fetches that revision. The included `config.yaml` controls context length, phone QC, type thresholds, and speaker splits. Use `--prepare-only` for parsing and length estimation or `--primary-only` for the primary split. `python -m unittest -v` runs the synthetic fixture tests and a short actual-model alignment test when the local snapshot is present.

## Outputs

- `data/` holds annotated occurrences, held-out surprisal, training-phone durations and mappings, lexical lengths, and all nine theoretical length formulations.
- `results/` holds metrics, paired differences, adjusted associations, coverage, reliability, objective values, diagnostics, figures, and environment and split manifests.
- `robustness/split_1/` and `robustness/split_2/` contain the same tables for alternate speaker partitions. The primary `results/` directory also contains cross-split summaries.
- `RESULTS.md` summarizes the findings and limitations.

## Methods

- Native word and phone labels are right-aligned timestamps. Context resets at track boundaries, excluded annotations and nonlexical labels, matched transcript line starts, retained sentence-ending punctuation, and sufficiently long pauses. Interviewer and third-speaker overlap markers are used where present. The native line and pause boundaries approximate spoken sentence structure.
- Fillers remain as lexical words when they have ordinary spellings. Contractions and hyphenated lexical entries remain in LM context and enter the all-lexical sensitivity analysis. The primary vocabulary keeps only lowercase ASCII alphabetic types.
- Train-only interpolated modified Kneser–Ney uses a single-discount fallback for sparse count-of-counts and a small additive continuation-unigram base for full probability mass. Training hapaxes and held-out OOVs map to `<unk>`. Zipf uses add-one counts normalized over each evaluation vocabulary, following the reference implementation.
- DistilGPT2 resets each context segment with its end-of-text token as BOS and scores complete observed words by summing byte-BPE token losses with up to 512 previous tokens. Byte coverage and token-to-word offsets are verified. These scores depend on tokenization and do not marginalize over possible lexical endings.
- Canonical forms use the most frequent valid training-speaker Buckeye dictionary sequence, with a deterministic tie-break. The pinned CMU dictionary supplies its first pronunciation for missing types. Phone QC uses train-only lexical midpoints, excludes known overlaps, and applies the configured duration bounds. Exact shared phone symbols are used in the proxy, including documented native syllabic phones. Unsupported mappings are absent from the proxy. Measured actual duration uses the test word intervals.
- Alpha is fitted without an intercept. The legacy reference script labels root weighted MSE as MSE. This experiment reports squared WMSE per its specification. The supplementary held-out-type estimates use a frequency- and length-stratified partition. Paired type intervals condition on a fixed predictor estimate. Alternate speaker splits assess sensitivity to sampling speakers separately.

[Piantadosi et al. (2011)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3048148/) · [Pimentel et al. (2023)](https://aclanthology.org/2023.emnlp-main.137/) · [Pimentel reference implementation](https://github.com/tpimentelms/optimality-of-word-lengths) · [Buckeye Corpus](https://buckeyecorpus.osu.edu/)
