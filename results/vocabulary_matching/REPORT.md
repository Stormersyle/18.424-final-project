# Buckeye vocabulary-matching check

This analysis subsets the saved predictor values from the original experiment. It uses the same held-out
surprisals, frequency estimates, and UID lengths, with an unweighted type-level correlation on each subset.
The main analysis uses the original alphabetic, pronunciation-matched vocabulary and the two-occurrence
test minimum. The pronunciation-missing analysis uses the separately saved broad predictors so missing
entries can be included. Neither analysis recalculates any predictor within a subset.

The primary outcome-matched sample has **1,664 types**. Training POS tags identify **1,315 content**, **108 function**, **76 mixed or other**, and **165 without a training tag**.

## Content words in the primary DistilGPT2 split

| Outcome | Predictor | Types | Spearman (95% CI) | Pearson (95% CI) |
|---|---|---:|---:|---:|
| Letters | Zipf | 1,315 | 0.329 (0.279 to 0.378) | 0.320 (0.274 to 0.365) |
| Letters | Piantadosi | 1,315 | 0.308 (0.253 to 0.357) | 0.305 (0.253 to 0.356) |
| Letters | Pimentel | 1,315 | 0.312 (0.262 to 0.363) | 0.301 (0.253 to 0.352) |
| Letters | RMS | 1,315 | 0.313 (0.260 to 0.362) | 0.306 (0.257 to 0.359) |
| Letters | Full-variance UID | 1,315 | 0.314 (0.262 to 0.362) | 0.303 (0.254 to 0.355) |
| Canonical phones | Zipf | 1,315 | 0.339 (0.291 to 0.388) | 0.326 (0.283 to 0.373) |
| Canonical phones | Piantadosi | 1,315 | 0.317 (0.264 to 0.367) | 0.318 (0.269 to 0.370) |
| Canonical phones | Pimentel | 1,315 | 0.318 (0.266 to 0.368) | 0.310 (0.262 to 0.359) |
| Canonical phones | RMS | 1,315 | 0.322 (0.269 to 0.371) | 0.318 (0.270 to 0.368) |
| Canonical phones | Full-variance UID | 1,315 | 0.321 (0.267 to 0.371) | 0.313 (0.265 to 0.360) |
| Canonical duration | Zipf | 1,315 | 0.358 (0.314 to 0.413) | 0.345 (0.303 to 0.392) |
| Canonical duration | Piantadosi | 1,315 | 0.319 (0.266 to 0.365) | 0.320 (0.269 to 0.363) |
| Canonical duration | Pimentel | 1,315 | 0.321 (0.271 to 0.366) | 0.312 (0.265 to 0.355) |
| Canonical duration | RMS | 1,315 | 0.323 (0.271 to 0.369) | 0.319 (0.272 to 0.363) |
| Canonical duration | Full-variance UID | 1,315 | 0.323 (0.273 to 0.369) | 0.314 (0.265 to 0.357) |

## Content-word ranges across all three speaker splits

Each range spans the four language models on each split.

| Outcome | Zipf Spearman | Zipf Pearson | Contextual Spearman | Contextual Pearson |
|---|---:|---:|---:|---:|
| Letters | 0.329 to 0.339 | 0.320 to 0.326 | 0.171 to 0.314 | 0.111 to 0.306 |
| Canonical phones | 0.332 to 0.339 | 0.314 to 0.326 | 0.155 to 0.322 | 0.092 to 0.318 |
| Canonical duration | 0.349 to 0.358 | 0.328 to 0.345 | 0.173 to 0.323 | 0.102 to 0.320 |

## Primary DistilGPT2 letter count by subset

The lower-frequency group has at most 4 training tokens. The high-frequency group has at least 42. Cutoffs are the outer quartiles of training count, with ties included.

| Subset | Types | Median training count | Zipf ρ / r | Range across contextual predictors, ρ / r |
|---|---:|---:|---:|---:|
| all matched | 1,664 | 13 | 0.447 / 0.456 | 0.387 to 0.391 / 0.378 to 0.385 |
| lower frequency | 468 | 1 | 0.164 / 0.159 | 0.214 to 0.221 / 0.224 to 0.236 |
| middle frequency | 779 | 14 | 0.164 / 0.164 | 0.247 to 0.266 / 0.251 to 0.265 |
| high frequency | 417 | 102 | 0.359 / 0.383 | 0.284 to 0.304 / 0.262 to 0.283 |
| content | 1,315 | 13 | 0.329 / 0.320 | 0.308 to 0.314 / 0.301 to 0.306 |
| function | 108 | 204.5 | 0.654 / 0.641 | 0.470 to 0.529 / 0.481 to 0.513 |
| content core | 1,223 | 13 | 0.336 / 0.329 | 0.279 to 0.284 / 0.283 to 0.288 |
| content train tagged 5plus | 1,007 | 20 | 0.291 / 0.274 | 0.288 to 0.300 / 0.286 to 0.293 |
| content lower frequency | 299 | 2 | 0.032 / 0.024 | 0.150 to 0.159 / 0.150 to 0.174 |
| content middle frequency | 739 | 14 | 0.168 / 0.167 | 0.243 to 0.263 / 0.250 to 0.264 |
| content high frequency | 277 | 81 | 0.113 / 0.105 | 0.210 to 0.229 / 0.206 to 0.228 |
| function lower frequency | 3 | 4 | — | — |
| function middle frequency | 27 | 21 | 0.109 / 0.071 | 0.110 to 0.152 / 0.165 to 0.194 |
| function high frequency | 78 | 397 | 0.597 / 0.579 | 0.379 to 0.466 / 0.424 to 0.483 |
| native pronunciation | 1,504 | 16 | 0.412 / 0.423 | 0.351 to 0.355 / 0.336 to 0.343 |
| cmudict fallback | 160 | 0 | — | 0.264 to 0.269 / 0.287 to 0.288 |

## Frequency-matched content and function types

Each draw used 84 types per class on the primary split. The two samples contain equal counts per power-of-two band of training frequency. Types are sampled without replacement within each draw. The intervals below describe draw variability conditional on these vocabularies.

| Predictor | Content median ρ | Function median ρ | Content minus function, median and 95% draw range |
|---|---:|---:|---:|
| Zipf | 0.347 | 0.560 | -0.211 (-0.382 to -0.065) |
| Piantadosi | 0.375 | 0.405 | -0.027 (-0.199 to 0.131) |
| Pimentel | 0.396 | 0.446 | -0.048 (-0.213 to 0.109) |
| RMS | 0.385 | 0.419 | -0.029 (-0.194 to 0.128) |
| Full-variance UID | 0.395 | 0.441 | -0.043 (-0.212 to 0.112) |

## Pronunciation coverage

The table uses the frozen broad-vocabulary predictors and orthographic letter count. Individual contextual
predictors and alternate speaker splits are in the CSV. The one-occurrence rows are descriptive checks.
A type with no native entry may still have an entry in CMUDict. Native coverage is partly a function
of training attestation, so these contrasts do not isolate a causal effect of dictionary coverage.

| Min. test count | Subset | Types | Median training count | Zipf ρ / r | Contextual range, ρ / r |
|---:|---|---:|---:|---:|---:|
| 2 | all alphabetic | 1,670 | 13 | 0.448 / 0.456 | 0.389 to 0.393 / 0.376 to 0.382 |
| 2 | native pronunciation | 1,504 | 16 | 0.412 / 0.423 | 0.351 to 0.355 / 0.336 to 0.343 |
| 2 | no native pronunciation | 166 | 0 | — | 0.237 to 0.242 / 0.248 to 0.252 |
| 2 | train seen no native | 0 | — | — | — |
| 2 | cmudict fallback | 160 | 0 | — | 0.264 to 0.269 / 0.287 to 0.288 |
| 2 | any pronunciation | 1,664 | 13 | 0.447 / 0.456 | 0.387 to 0.391 / 0.378 to 0.385 |
| 2 | no pronunciation | 6 | 0 | — | — |
| 1 | all alphabetic | 3,209 | 4 | 0.399 / 0.417 | 0.335 to 0.355 / 0.314 to 0.335 |
| 1 | native pronunciation | 2,404 | 8 | 0.378 / 0.402 | 0.301 to 0.325 / 0.274 to 0.301 |
| 1 | no native pronunciation | 805 | 0 | — | 0.179 to 0.180 / 0.194 to 0.194 |
| 1 | train seen no native | 0 | — | — | — |
| 1 | cmudict fallback | 751 | 0 | — | 0.167 to 0.169 / 0.173 to 0.174 |
| 1 | any pronunciation | 3,155 | 4 | 0.396 / 0.414 | 0.327 to 0.349 / 0.304 to 0.327 |
| 1 | no pronunciation | 54 | 0 | — | 0.178 to 0.184 / 0.154 to 0.159 |

All primary types without a native pronunciation were unseen in training. Their Zipf predictions
are identical, so the Zipf correlation is undefined in that group.

## Classification and uncertainty

- Content types have nouns, adjectives, lexical verbs, or adverbs in at least 80% of their tagged training
  occurrences. The stricter content analysis omits adverb tags. Forms of *be*, *have*, and *do* and
  selected ambiguous adverbs are excluded from the content classification. The report also checks content
  types with at least five tagged training occurrences.
- Function types have closed-class tags in at least 80% of their tagged training occurrences. Mixed,
  compound, interjection, other, and untagged occurrences do not qualify a type for either class.
- Intervals in the subset table are percentile intervals from paired type resampling with frozen predictors.
  Estimates require at least 10 eligible types and variation in both variables.
- Both correlation metrics use each type once. A difference between the pooled and within-class correlations
  can reflect restricted frequency or length ranges and should be interpreted within Buckeye.

Run from the existing RunPod workspace with `python vocabulary_matching.py`.
