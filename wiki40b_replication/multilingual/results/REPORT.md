# Multilingual Wiki40B word-length replication with trigrams

**Completed languages: 12 of 12.** The shared tables contain all twelve remaining languages.

The experiment uses the original Wiki40B splits, wordform filters, and training-frequency rankings.
Each language uses a word-level KenLM trigram with interpolated modified Kneser–Ney, trained on its
whole training split. Context resets at each article boundary. The original paper estimated its main
contextual predictors with UnigramLM transformers, so this run tests the n-gram adaptation of that analysis.

Each predictor cell shows **Spearman ρ / Pearson r**, with one vote per type. The last column uses
the frequency-weighted squared error with a zero-intercept scale fit. Each condition compares all five
predictors on the same word types.

## Characters in the alphabetic vocabulary

| Language | Types | Zipf | Piantadosi | Pimentel | RMS | UID | Lowest WMSE |
|---|---:|---:|---:|---:|---:|---:|---|
| German | 25,000 | 0.174 / 0.212 | 0.085 / 0.068 | 0.004 / 0.013 | 0.056 / 0.048 | 0.030 / 0.031 | Zipf (4.164) |
| Greek | 25,000 | 0.143 / 0.190 | 0.134 / 0.138 | 0.119 / 0.125 | 0.131 / 0.135 | 0.125 / 0.131 | Zipf (3.384) |
| Spanish | 25,000 | 0.097 / 0.140 | 0.049 / 0.064 | -0.024 / 0.005 | 0.022 / 0.042 | -0.000 / 0.027 | Zipf (3.002) |
| Estonian | 25,000 | 0.213 / 0.237 | 0.095 / 0.053 | 0.122 / 0.064 | 0.106 / 0.058 | 0.116 / 0.056 | Zipf (4.084) |
| Finnish | 25,000 | 0.163 / 0.185 | 0.035 / 0.011 | 0.053 / 0.036 | 0.043 / 0.020 | 0.049 / 0.029 | Zipf (5.424) |
| Hebrew | 25,000 | 0.204 / 0.230 | 0.053 / 0.027 | 0.080 / 0.060 | 0.065 / 0.040 | 0.075 / 0.052 | Zipf (1.514) |
| Italian | 25,000 | 0.112 / 0.156 | 0.072 / 0.087 | -0.005 / 0.022 | 0.045 / 0.064 | 0.020 / 0.045 | Zipf (3.489) |
| Korean | 25,000 | 0.195 / 0.211 | 0.082 / 0.057 | 0.102 / 0.080 | 0.090 / 0.065 | 0.098 / 0.071 | Zipf (0.693) |
| Dutch | 25,000 | 0.125 / 0.168 | 0.127 / 0.126 | 0.048 / 0.064 | 0.100 / 0.105 | 0.076 / 0.086 | Zipf (3.310) |
| Norwegian | 25,000 | 0.162 / 0.206 | 0.112 / 0.094 | 0.088 / 0.078 | 0.105 / 0.089 | 0.097 / 0.080 | Zipf (3.064) |
| Russian | 25,000 | 0.155 / 0.197 | 0.080 / 0.077 | 0.084 / 0.096 | 0.083 / 0.085 | 0.084 / 0.091 | Zipf (5.023) |
| Turkish | 25,000 | 0.179 / 0.207 | 0.065 / 0.068 | 0.071 / 0.071 | 0.071 / 0.072 | 0.073 / 0.071 | Zipf (4.643) |

## Phonemes from language-specific eSpeak-NG pronunciations

| Language | Types | Zipf | Piantadosi | Pimentel | RMS | UID | Lowest WMSE |
|---|---:|---:|---:|---:|---:|---:|---|
| German | 24,765 | 0.183 / 0.224 | 0.077 / 0.058 | 0.010 / 0.018 | 0.053 / 0.043 | 0.031 / 0.032 | Zipf (3.018) |
| Greek | 25,000 | 0.137 / 0.182 | 0.141 / 0.143 | 0.128 / 0.135 | 0.138 / 0.143 | 0.134 / 0.139 | Zipf (3.216) |
| Spanish | 25,000 | 0.088 / 0.132 | 0.045 / 0.060 | -0.033 / -0.004 | 0.016 / 0.036 | -0.008 / 0.019 | Zipf (3.070) |
| Estonian | 25,000 | 0.212 / 0.235 | 0.097 / 0.056 | 0.123 / 0.067 | 0.107 / 0.060 | 0.117 / 0.059 | Zipf (3.739) |
| Finnish | 25,000 | 0.180 / 0.200 | 0.044 / 0.015 | 0.072 / 0.048 | 0.056 / 0.027 | 0.066 / 0.037 | Zipf (4.464) |
| Hebrew | 25,000 | 0.191 / 0.218 | 0.055 / 0.032 | 0.077 / 0.059 | 0.065 / 0.043 | 0.073 / 0.053 | Zipf (1.620) |
| Italian | 24,931 | 0.109 / 0.153 | 0.065 / 0.079 | -0.008 / 0.019 | 0.040 / 0.058 | 0.015 / 0.040 | Zipf (3.267) |
| Korean | 25,000 | 0.192 / 0.214 | 0.089 / 0.061 | 0.108 / 0.087 | 0.097 / 0.070 | 0.105 / 0.078 | Zipf (4.258) |
| Dutch | 24,961 | 0.133 / 0.178 | 0.124 / 0.124 | 0.055 / 0.072 | 0.101 / 0.106 | 0.079 / 0.091 | Zipf (2.700) |
| Norwegian | 24,999 | 0.163 / 0.207 | 0.116 / 0.098 | 0.092 / 0.082 | 0.110 / 0.093 | 0.102 / 0.084 | Zipf (2.871) |
| Russian | 25,000 | 0.155 / 0.197 | 0.077 / 0.073 | 0.086 / 0.098 | 0.082 / 0.083 | 0.085 / 0.091 | Zipf (4.722) |
| Turkish | 25,000 | 0.178 / 0.208 | 0.067 / 0.070 | 0.072 / 0.073 | 0.072 / 0.074 | 0.074 / 0.073 | Zipf (4.506) |

## English-reference duration sensitivity

This proxy adds the twelve durations from the English figure for exact IPA segment matches.
Each row uses only pronunciations fully covered by those twelve values, with at least five eligible types.
The available sample varies by language. The timing scale is shared with the English figure.

| Language | Types | Zipf | Piantadosi | Pimentel | RMS | UID | Lowest WMSE |
|---|---:|---:|---:|---:|---:|---:|---|
| German | 60 | -0.063 / 0.137 | -0.015 / 0.064 | -0.196 / -0.035 | -0.105 / 0.019 | -0.141 / 0.003 | RMS (2566.832) |
| Greek | 25 | -0.004 / 0.346 | -0.084 / 0.072 | -0.139 / 0.113 | -0.136 / 0.091 | -0.129 / 0.125 | Pimentel (330.566) |
| Spanish | 31 | 0.556 / 0.576 | 0.522 / 0.453 | 0.663 / 0.611 | 0.553 / 0.527 | 0.581 / 0.560 | UID (189.355) |
| Estonian | 13 | 0.180 / 0.173 | 0.373 / 0.237 | 0.376 / 0.194 | 0.373 / 0.241 | 0.385 / 0.225 | Zipf (3927.883) |
| Finnish | 15 | 0.765 / 0.598 | 0.301 / -0.105 | 0.433 / -0.173 | 0.329 / -0.134 | 0.371 / -0.192 | Zipf (3576.619) |
| Hebrew | 70 | 0.156 / 0.192 | 0.101 / 0.082 | 0.120 / 0.134 | 0.096 / 0.104 | 0.101 / 0.122 | UID (1865.008) |
| Italian | 46 | 0.371 / 0.423 | 0.094 / 0.026 | 0.123 / 0.033 | 0.107 / 0.029 | 0.114 / 0.018 | UID (4507.915) |
| Korean | 18 | 0.417 / 0.353 | 0.574 / 0.484 | 0.363 / 0.358 | 0.449 / 0.450 | 0.373 / 0.399 | Zipf (560.966) |
| Dutch | 114 | 0.287 / 0.333 | 0.248 / 0.235 | 0.229 / 0.261 | 0.248 / 0.248 | 0.242 / 0.259 | UID (786.822) |
| Norwegian | 72 | 0.136 / 0.168 | 0.101 / 0.079 | 0.033 / 0.067 | 0.056 / 0.073 | 0.040 / 0.070 | Zipf (5325.096) |
| Russian | 19 | 0.434 / 0.446 | 0.460 / 0.445 | 0.424 / 0.438 | 0.509 / 0.453 | 0.499 / 0.455 | Pimentel (1435.315) |
| Turkish | 104 | 0.302 / 0.254 | 0.200 / 0.158 | 0.232 / 0.169 | 0.223 / 0.165 | 0.229 / 0.160 | Zipf (7529.303) |

## English trigram reference

The completed English trigram used the same predictors and scoring scales for letter count.

| Predictor | Spearman | Pearson | WMSE |
|---|---:|---:|---:|
| Zipf | 0.091 | 0.129 | 2.984 |
| Piantadosi | 0.127 | 0.144 | 3.502 |
| Pimentel | 0.050 | 0.088 | 3.151 |
| RMS | 0.100 | 0.125 | 3.257 |
| UID | 0.076 | 0.110 | 3.071 |

## Test and pronunciation coverage

| Language | Test words | OOV | Bits per raw character | Alphabetic types | Phoneme coverage | English figure coverage |
|---|---:|---:|---:|---:|---:|---:|
| German | 32,142,608 | 1.83% | 1.358 | 896,700 | 24,765 / 25,000 | 60 / 25,000 |
| Greek | 2,240,842 | 3.46% | 1.455 | 120,292 | 25,000 / 25,000 | 25 / 25,000 |
| Spanish | 21,470,230 | 1.36% | 1.406 | 331,731 | 25,000 / 25,000 | 31 / 25,000 |
| Estonian | 999,314 | 8.26% | 1.661 | 123,856 | 25,000 / 25,000 | 13 / 25,000 |
| Finnish | 2,741,762 | 6.54% | 1.471 | 318,498 | 25,000 / 25,000 | 15 / 25,000 |
| Hebrew | 4,153,596 | 2.83% | 1.989 | 208,071 | 25,000 / 25,000 | 70 / 25,000 |
| Italian | 14,500,399 | 1.36% | 1.398 | 268,979 | 24,931 / 25,000 | 46 / 25,000 |
| Korean | 1,953,941 | 10.39% | 3.196 | 331,084 | 25,000 / 25,000 | 18 / 25,000 |
| Dutch | 6,811,155 | 2.26% | 1.439 | 227,454 | 24,961 / 25,000 | 114 / 25,000 |
| Norwegian | 2,672,921 | 3.81% | 1.564 | 164,402 | 24,999 / 25,000 | 72 / 25,000 |
| Russian | 15,824,161 | 2.43% | 1.445 | 546,173 | 25,000 / 25,000 | 19 / 25,000 |
| Turkish | 1,704,910 | 5.01% | 1.526 | 148,479 | 25,000 / 25,000 | 104 / 25,000 |

The pinned Russian test split has 51,885 articles and produced 15,824,161 scored whitespace words. The paper’s Table 1 reports 31,624,777 tokens for its unfiltered Russian evaluation. The complete pinned test split was used here.

## Measurement details

- The pinned Hugging Face revision is 06bfe584d8193cf58f79c6354ecc2a2b94a7deea. Per-language manifests record verified SHA-256 digests.
- The twelve non-English configurations store articles as escaped UTF-8 byte strings. The export decodes
  those strings before applying the released article-marker and whitespace normalization.
- Orthographic length counts Unicode code points, including Hangul syllable blocks in Korean. The alphabet
  lookup follows the released analysis, including its script fallbacks.
- Phone counts use language-specific eSpeak-NG boundaries. These are G2P estimates for written forms, including
  forms with ambiguous pronunciations such as unvocalized Hebrew and stress-ambiguous Russian.
- The complete-case duration sensitivity uses the English figure as a common reference. Language-specific
  timing estimates require matched duration data.
- The CSVs include 10k and punctuation-filter checks, primary-condition confidence intervals, held-out-type
  errors, partial correlations, and pairwise predictor differences.

[Pimentel et al. (2023)](https://aclanthology.org/2023.emnlp-main.137/) · [Released analysis](https://github.com/tpimentelms/optimality-of-word-lengths) · [Google Wiki40B](https://huggingface.co/datasets/google/wiki40b)
