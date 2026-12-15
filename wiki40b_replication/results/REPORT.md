# Pimentel et al. English Wiki40B replication

The original comparison uses alphabetic English types ranked by training frequency, capped at
25,000. The new analyses add RMS surprisal and full-variance UID and evaluate the new outcomes
on vocabulary matched across the transformer and word 3-gram. The duration measured from the
figure uses only complete pronunciations. A separate sensitivity analysis backfills unavailable
phone durations with the earlier Buckeye training-speaker means.

| Vocabulary | LM | Outcome | Predictor | Types | Spearman | Pearson | WMSE | Legacy root-WMSE |
|---|---|---|---|---:|---:|---:|---:|---:|
| original_top25000 | fairseq_unigramlm | letters | zipf | 25,000 | 0.0906 | 0.1287 | 2.9844 | 1.7275 |
| original_top25000 | fairseq_unigramlm | letters | piantadosi | 25,000 | 0.2062 | 0.2144 | 3.9255 | 1.9813 |
| original_top25000 | fairseq_unigramlm | letters | pimentel | 25,000 | 0.1122 | 0.1343 | 3.1996 | 1.7887 |
| original_top25000 | fairseq_unigramlm | letters | rms | 25,000 | 0.1759 | 0.1900 | 3.4050 | 1.8453 |
| original_top25000 | fairseq_unigramlm | letters | uid | 25,000 | 0.1525 | 0.1709 | 3.2078 | 1.7910 |
| matched_letters | fairseq_unigramlm | letters | zipf | 25,000 | 0.0906 | 0.1287 | 2.9844 | 1.7275 |
| matched_letters | fairseq_unigramlm | letters | piantadosi | 25,000 | 0.2062 | 0.2144 | 3.9255 | 1.9813 |
| matched_letters | fairseq_unigramlm | letters | pimentel | 25,000 | 0.1122 | 0.1343 | 3.1996 | 1.7887 |
| matched_letters | fairseq_unigramlm | letters | rms | 25,000 | 0.1759 | 0.1900 | 3.4050 | 1.8453 |
| matched_letters | fairseq_unigramlm | letters | uid | 25,000 | 0.1525 | 0.1709 | 3.2078 | 1.7910 |
| matched_letters | kenlm_3gram_mkn | letters | zipf | 25,000 | 0.0906 | 0.1287 | 2.9844 | 1.7275 |
| matched_letters | kenlm_3gram_mkn | letters | piantadosi | 25,000 | 0.1274 | 0.1437 | 3.5019 | 1.8713 |
| matched_letters | kenlm_3gram_mkn | letters | pimentel | 25,000 | 0.0502 | 0.0879 | 3.1510 | 1.7751 |
| matched_letters | kenlm_3gram_mkn | letters | rms | 25,000 | 0.1000 | 0.1248 | 3.2575 | 1.8048 |
| matched_letters | kenlm_3gram_mkn | letters | uid | 25,000 | 0.0763 | 0.1099 | 3.0713 | 1.7525 |
| matched_phonemes | fairseq_unigramlm | phonemes | zipf | 25,000 | 0.0975 | 0.1353 | 2.5024 | 1.5819 |
| matched_phonemes | fairseq_unigramlm | phonemes | piantadosi | 25,000 | 0.1842 | 0.1929 | 3.2276 | 1.7965 |
| matched_phonemes | fairseq_unigramlm | phonemes | pimentel | 25,000 | 0.0942 | 0.1155 | 2.6508 | 1.6281 |
| matched_phonemes | fairseq_unigramlm | phonemes | rms | 25,000 | 0.1549 | 0.1689 | 2.8297 | 1.6822 |
| matched_phonemes | fairseq_unigramlm | phonemes | uid | 25,000 | 0.1324 | 0.1506 | 2.6730 | 1.6349 |
| matched_phonemes | kenlm_3gram_mkn | phonemes | zipf | 25,000 | 0.0975 | 0.1353 | 2.5024 | 1.5819 |
| matched_phonemes | kenlm_3gram_mkn | phonemes | piantadosi | 25,000 | 0.1310 | 0.1450 | 2.8925 | 1.7007 |
| matched_phonemes | kenlm_3gram_mkn | phonemes | pimentel | 25,000 | 0.0571 | 0.0937 | 2.6118 | 1.6161 |
| matched_phonemes | kenlm_3gram_mkn | phonemes | rms | 25,000 | 0.1048 | 0.1278 | 2.7050 | 1.6447 |
| matched_phonemes | kenlm_3gram_mkn | phonemes | uid | 25,000 | 0.0821 | 0.1141 | 2.5663 | 1.6020 |
| matched_figure_ms | fairseq_unigramlm | figure_ms | zipf | 259 | 0.0433 | 0.0609 | 3628.9879 | 60.2411 |
| matched_figure_ms | fairseq_unigramlm | figure_ms | piantadosi | 259 | 0.1970 | 0.2057 | 3324.7879 | 57.6610 |
| matched_figure_ms | fairseq_unigramlm | figure_ms | pimentel | 259 | 0.1986 | 0.1894 | 3327.7069 | 57.6863 |
| matched_figure_ms | fairseq_unigramlm | figure_ms | rms | 259 | 0.2109 | 0.2065 | 3268.5120 | 57.1709 |
| matched_figure_ms | fairseq_unigramlm | figure_ms | uid | 259 | 0.2098 | 0.2075 | 3678.9274 | 60.6542 |
| matched_figure_ms | kenlm_3gram_mkn | figure_ms | zipf | 259 | 0.0433 | 0.0609 | 3628.9879 | 60.2411 |
| matched_figure_ms | kenlm_3gram_mkn | figure_ms | piantadosi | 259 | 0.1676 | 0.1582 | 3450.6814 | 58.7425 |
| matched_figure_ms | kenlm_3gram_mkn | figure_ms | pimentel | 259 | 0.0952 | 0.0903 | 3415.4232 | 58.4416 |
| matched_figure_ms | kenlm_3gram_mkn | figure_ms | rms | 259 | 0.1408 | 0.1333 | 3402.5908 | 58.3317 |
| matched_figure_ms | kenlm_3gram_mkn | figure_ms | uid | 259 | 0.1209 | 0.1217 | 3605.6998 | 60.0475 |
| matched_figure_and_buckeye_ms | fairseq_unigramlm | figure_and_buckeye_ms | zipf | 25,000 | 0.1147 | 0.1538 | 12843.9788 | 113.3313 |
| matched_figure_and_buckeye_ms | fairseq_unigramlm | figure_and_buckeye_ms | piantadosi | 25,000 | 0.1603 | 0.1654 | 17324.1935 | 131.6214 |
| matched_figure_and_buckeye_ms | fairseq_unigramlm | figure_and_buckeye_ms | pimentel | 25,000 | 0.0823 | 0.1007 | 14178.8864 | 119.0751 |
| matched_figure_and_buckeye_ms | fairseq_unigramlm | figure_and_buckeye_ms | rms | 25,000 | 0.1348 | 0.1454 | 15127.3844 | 122.9934 |
| matched_figure_and_buckeye_ms | fairseq_unigramlm | figure_and_buckeye_ms | uid | 25,000 | 0.1154 | 0.1307 | 14726.6265 | 121.3533 |
| matched_figure_and_buckeye_ms | kenlm_3gram_mkn | figure_and_buckeye_ms | zipf | 25,000 | 0.1147 | 0.1538 | 12843.9788 | 113.3313 |
| matched_figure_and_buckeye_ms | kenlm_3gram_mkn | figure_and_buckeye_ms | piantadosi | 25,000 | 0.1269 | 0.1415 | 14778.4126 | 121.5665 |
| matched_figure_and_buckeye_ms | kenlm_3gram_mkn | figure_and_buckeye_ms | pimentel | 25,000 | 0.0650 | 0.1032 | 13388.4340 | 115.7084 |
| matched_figure_and_buckeye_ms | kenlm_3gram_mkn | figure_and_buckeye_ms | rms | 25,000 | 0.1055 | 0.1295 | 13801.5171 | 117.4799 |
| matched_figure_and_buckeye_ms | kenlm_3gram_mkn | figure_and_buckeye_ms | uid | 25,000 | 0.0864 | 0.1200 | 13462.3161 | 116.0272 |

## Pronunciation coverage

- original ranked types · 25,000
- english alphabetic types · 609,839
- with phoneme count · 25,000
- figure only duration · 259
- figure plus buckeye duration · 25,000
- matched across language models · 25,000

## Held-out language-model diagnostics

| Model | Scored lexical words | Model tokens | Bits per raw character |
|---|---:|---:|---:|
| fairseq_unigramlm | 78,392,550 | 109,346,862 | 1.1107 |
| kenlm_3gram_mkn | 78,391,442 | 78,553,718 | 1.4414 |

Bits per raw character use the released definition, including line endings in the denominator.

## Replication details

- The 2023 paper specifies UnigramLM, while its released wrapper defaults to BPE. This run follows the
  paper for segmentation and uses the pinned Fairseq fork and released training settings.
- The pinned Hugging Face English Wiki40B split is in a Parquet representation of the Google dataset.
  The paper used TensorFlow Datasets. The Hugging Face shard order was retained. The authors’ original
  tokenizer, article order, and transformer checkpoint were unavailable for byte-level comparison.
- The published paper gives English Spearman correlations of approximately 0.09 for Zipf and 0.21 for
  mean contextual surprisal under UnigramLM. The original comparison above can be compared with those values.
- Orthographic character counts use the original case-sensitive vocabulary. Pronunciation lookup uses
  lowercased CMUDict forms and the first listed pronunciation, with g2p-en for absent forms.
- Legacy root-WMSE is the square root of the weighted error, as computed in the reference analysis script.
  The WMSE column preserves squared units.

[Paper](https://aclanthology.org/2023.emnlp-main.137/) · [Wiki40B](https://huggingface.co/datasets/google/wiki40b) · [Training code](https://github.com/tpimentelms/fairseq-lm-train-and-eval)
