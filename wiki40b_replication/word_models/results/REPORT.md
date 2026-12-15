# Word length with 2-grams, 3-grams, CBOW and skip-gram

Wiki40B languages completed **13 / 13**. Buckeye completed all three original speaker splits.

Each predictor cell shows **Spearman ρ / Pearson r**, across word types. The last column gives the lowest frequency-weighted squared error (WMSE) in that row after fitting a scale through the origin. All four models use identical test types and tokens within each outcome.

[Full scores](metrics.csv) · [Coverage](coverage.csv) · [Paired comparisons](pairwise.csv) · [UID optimizer audit](objectives.csv) · [Neural scoring audit](neural_scoring.csv)

## Buckeye primary split

The primary split has 1,664 types and 35,863 tokens. The neural vocabulary contains 1,504 of those types, covering 35,454 tokens. All three speaker splits and the analysis restricted to known neural targets are in the CSV.

### Letters

| Model | Types | Zipf | Piantadosi | Pimentel | RMS | Full-variance UID | Lowest WMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2-gram | 1,664 | 0.447 / 0.456 | 0.142 / 0.107 | 0.132 / 0.079 | 0.136 / 0.094 | 0.132 / 0.077 | Zipf (2.070) |
| 3-gram | 1,664 | 0.447 / 0.456 | 0.148 / 0.119 | 0.133 / 0.083 | 0.140 / 0.103 | 0.135 / 0.082 | Zipf (2.070) |
| CBOW | 1,664 | 0.447 / 0.456 | 0.388 / 0.382 | 0.383 / 0.372 | 0.386 / 0.379 | 0.384 / 0.378 | Zipf (2.070) |
| Skip-gram | 1,664 | 0.447 / 0.456 | 0.406 / 0.405 | 0.404 / 0.403 | 0.405 / 0.404 | 0.404 / 0.404 | Zipf (2.070) |

### Phonemes

| Model | Types | Zipf | Piantadosi | Pimentel | RMS | Full-variance UID | Lowest WMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2-gram | 1,664 | 0.465 / 0.458 | 0.142 / 0.088 | 0.132 / 0.061 | 0.136 / 0.075 | 0.133 / 0.058 | Zipf (1.427) |
| 3-gram | 1,664 | 0.465 / 0.458 | 0.150 / 0.102 | 0.133 / 0.065 | 0.141 / 0.086 | 0.135 / 0.064 | Zipf (1.427) |
| CBOW | 1,664 | 0.465 / 0.458 | 0.404 / 0.382 | 0.396 / 0.371 | 0.401 / 0.378 | 0.397 / 0.376 | Zipf (1.427) |
| Skip-gram | 1,664 | 0.465 / 0.458 | 0.423 / 0.406 | 0.421 / 0.403 | 0.422 / 0.405 | 0.421 / 0.405 | Zipf (1.427) |

### Summed phone duration

| Model | Types | Zipf | Piantadosi | Pimentel | RMS | Full-variance UID | Lowest WMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2-gram | 1,664 | 0.484 / 0.475 | 0.141 / 0.084 | 0.131 / 0.056 | 0.135 / 0.072 | 0.132 / 0.053 | Zipf (8,317.695) |
| 3-gram | 1,664 | 0.484 / 0.475 | 0.148 / 0.099 | 0.132 / 0.061 | 0.140 / 0.082 | 0.134 / 0.060 | Zipf (8,317.695) |
| CBOW | 1,664 | 0.484 / 0.475 | 0.420 / 0.395 | 0.412 / 0.384 | 0.417 / 0.391 | 0.413 / 0.389 | Zipf (8,317.695) |
| Skip-gram | 1,664 | 0.484 / 0.475 | 0.438 / 0.420 | 0.436 / 0.418 | 0.437 / 0.419 | 0.436 / 0.419 | Zipf (8,317.695) |

### Buckeye sensitivity to unknown target words

The table gives Piantadosi’s Spearman ρ averaged across the three speaker splits. The exact split-level coefficients for all predictors are in the full scores.

| Outcome | Target scope | 2-gram | 3-gram | CBOW | Skip-gram |
| --- | --- | ---: | ---: | ---: | ---: |
| Letters | Original | 0.128 | 0.131 | 0.384 | 0.401 |
| Letters | Known neural targets | 0.276 | 0.277 | 0.372 | 0.389 |
| Letters | Known to all four models | 0.380 | 0.379 | 0.369 | 0.387 |
| Phonemes | Original | 0.120 | 0.123 | 0.396 | 0.412 |
| Phonemes | Known neural targets | 0.277 | 0.278 | 0.380 | 0.397 |
| Phonemes | Known to all four models | 0.385 | 0.384 | 0.374 | 0.391 |
| Summed phone duration | Original | 0.129 | 0.132 | 0.410 | 0.425 |
| Summed phone duration | Known neural targets | 0.287 | 0.289 | 0.396 | 0.413 |
| Summed phone duration | Known to all four models | 0.398 | 0.397 | 0.391 | 0.408 |

## Wiki40B across languages

For each model and outcome, the table summarizes the median across languages of the strongest contextual predictor in each language. A contextual win means at least one of the four contextual predictors beats Zipf under the named metric. Predictor selection is descriptive and may differ across languages and metrics.

| Outcome | Model | Best contextual ρ, median | Best contextual r, median | Zipf ρ/r median | Contextual wins ρ / r / WMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Letters | 2-gram | 0.100 | 0.082 | 0.162 / 0.197 | 3 / 1 / 0 |
| Letters | 3-gram | 0.085 | 0.080 | 0.162 / 0.197 | 2 / 1 / 0 |
| Letters | CBOW | 0.059 | 0.076 | 0.162 / 0.197 | 0 / 0 / 0 |
| Letters | Skip-gram | 0.082 | 0.112 | 0.162 / 0.197 | 0 / 0 / 0 |
| Phonemes | 2-gram | 0.106 | 0.084 | 0.163 / 0.200 | 3 / 1 / 0 |
| Phonemes | 3-gram | 0.086 | 0.079 | 0.163 / 0.200 | 2 / 1 / 0 |
| Phonemes | CBOW | 0.066 | 0.080 | 0.163 / 0.200 | 0 / 0 / 0 |
| Phonemes | Skip-gram | 0.084 | 0.117 | 0.163 / 0.200 | 0 / 0 / 0 |
| Summed phone duration | 2-gram | 0.105 | 0.082 | 0.165 / 0.191 | 1 / 1 / 0 |
| Summed phone duration | 3-gram | 0.077 | 0.080 | 0.165 / 0.191 | 1 / 0 / 0 |
| Summed phone duration | CBOW | 0.064 | 0.078 | 0.165 / 0.191 | 0 / 0 / 0 |
| Summed phone duration | Skip-gram | 0.089 | 0.115 | 0.165 / 0.191 | 0 / 0 / 0 |

### Letters

| Language | Model | Types | Zipf | Piantadosi | Pimentel | RMS | Full-variance UID | Lowest WMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | 2-gram | 25,000 | 0.091 / 0.129 | 0.142 / 0.166 | 0.080 / 0.117 | 0.119 / 0.148 | 0.095 / 0.131 | Zipf (2.984) |
| English | 3-gram | 25,000 | 0.091 / 0.129 | 0.127 / 0.144 | 0.050 / 0.088 | 0.100 / 0.125 | 0.076 / 0.110 | Zipf (2.984) |
| English | CBOW | 25,000 | 0.091 / 0.129 | 0.049 / 0.091 | 0.029 / 0.075 | 0.042 / 0.086 | 0.035 / 0.082 | Zipf (2.984) |
| English | Skip-gram | 25,000 | 0.091 / 0.129 | 0.076 / 0.116 | 0.061 / 0.104 | 0.071 / 0.111 | 0.063 / 0.107 | Zipf (2.984) |
| German | 2-gram | 25,000 | 0.174 / 0.212 | 0.135 / 0.143 | 0.053 / 0.077 | 0.103 / 0.117 | 0.071 / 0.093 | Zipf (4.164) |
| German | 3-gram | 25,000 | 0.174 / 0.212 | 0.085 / 0.068 | 0.004 / 0.013 | 0.056 / 0.048 | 0.030 / 0.031 | Zipf (4.164) |
| German | CBOW | 25,000 | 0.174 / 0.212 | 0.019 / 0.023 | 0.002 / 0.020 | 0.012 / 0.022 | 0.006 / 0.023 | Zipf (4.164) |
| German | Skip-gram | 25,000 | 0.174 / 0.212 | 0.082 / 0.095 | 0.065 / 0.088 | 0.075 / 0.092 | 0.067 / 0.089 | Zipf (4.164) |
| Spanish | 2-gram | 25,000 | 0.097 / 0.140 | 0.029 / 0.051 | -0.017 / 0.016 | 0.012 / 0.037 | -0.005 / 0.027 | Zipf (3.002) |
| Spanish | 3-gram | 25,000 | 0.097 / 0.140 | 0.049 / 0.064 | -0.024 / 0.005 | 0.022 / 0.042 | -0.000 / 0.027 | Zipf (3.002) |
| Spanish | CBOW | 25,000 | 0.097 / 0.140 | -0.027 / 0.004 | -0.053 / -0.018 | -0.037 / -0.005 | -0.047 / -0.010 | Zipf (3.002) |
| Spanish | Skip-gram | 25,000 | 0.097 / 0.140 | 0.010 / 0.043 | -0.009 / 0.028 | 0.002 / 0.036 | -0.008 / 0.030 | Zipf (3.002) |
| Russian | 2-gram | 25,000 | 0.155 / 0.197 | 0.097 / 0.099 | 0.087 / 0.102 | 0.096 / 0.102 | 0.092 / 0.103 | Zipf (5.023) |
| Russian | 3-gram | 25,000 | 0.155 / 0.197 | 0.080 / 0.077 | 0.084 / 0.096 | 0.083 / 0.085 | 0.084 / 0.091 | Zipf (5.023) |
| Russian | CBOW | 25,000 | 0.155 / 0.197 | 0.057 / 0.066 | 0.061 / 0.076 | 0.060 / 0.071 | 0.061 / 0.075 | Zipf (5.023) |
| Russian | Skip-gram | 25,000 | 0.155 / 0.197 | 0.065 / 0.077 | 0.065 / 0.083 | 0.066 / 0.080 | 0.065 / 0.083 | Zipf (5.023) |
| Italian | 2-gram | 25,000 | 0.112 / 0.156 | 0.060 / 0.082 | 0.009 / 0.039 | 0.041 / 0.066 | 0.020 / 0.050 | Zipf (3.489) |
| Italian | 3-gram | 25,000 | 0.112 / 0.156 | 0.072 / 0.087 | -0.005 / 0.022 | 0.045 / 0.064 | 0.020 / 0.045 | Zipf (3.489) |
| Italian | CBOW | 25,000 | 0.112 / 0.156 | -0.001 / 0.028 | -0.027 / 0.004 | -0.009 / 0.019 | -0.020 / 0.012 | Zipf (3.489) |
| Italian | Skip-gram | 25,000 | 0.112 / 0.156 | 0.033 / 0.066 | 0.016 / 0.051 | 0.027 / 0.060 | 0.017 / 0.054 | Zipf (3.489) |
| Dutch | 2-gram | 25,000 | 0.125 / 0.168 | 0.144 / 0.155 | 0.073 / 0.095 | 0.118 / 0.133 | 0.092 / 0.111 | Zipf (3.310) |
| Dutch | 3-gram | 25,000 | 0.125 / 0.168 | 0.127 / 0.126 | 0.048 / 0.064 | 0.100 / 0.105 | 0.076 / 0.086 | Zipf (3.310) |
| Dutch | CBOW | 25,000 | 0.125 / 0.168 | 0.059 / 0.076 | 0.041 / 0.060 | 0.053 / 0.070 | 0.046 / 0.066 | Zipf (3.310) |
| Dutch | Skip-gram | 25,000 | 0.125 / 0.168 | 0.107 / 0.128 | 0.095 / 0.119 | 0.102 / 0.125 | 0.096 / 0.121 | Zipf (3.310) |
| Finnish | 2-gram | 25,000 | 0.163 / 0.185 | 0.046 / 0.029 | 0.054 / 0.038 | 0.051 / 0.033 | 0.054 / 0.036 | Zipf (5.424) |
| Finnish | 3-gram | 25,000 | 0.163 / 0.185 | 0.035 / 0.011 | 0.053 / 0.036 | 0.043 / 0.020 | 0.049 / 0.029 | Zipf (5.424) |
| Finnish | CBOW | 25,000 | 0.163 / 0.185 | 0.037 / 0.014 | 0.050 / 0.034 | 0.043 / 0.022 | 0.048 / 0.031 | Zipf (5.424) |
| Finnish | Skip-gram | 25,000 | 0.163 / 0.185 | 0.056 / 0.036 | 0.062 / 0.046 | 0.058 / 0.041 | 0.061 / 0.046 | Zipf (5.424) |
| Greek | 2-gram | 25,000 | 0.143 / 0.190 | 0.146 / 0.156 | 0.127 / 0.139 | 0.141 / 0.152 | 0.133 / 0.146 | Zipf (3.384) |
| Greek | 3-gram | 25,000 | 0.143 / 0.190 | 0.134 / 0.138 | 0.119 / 0.125 | 0.131 / 0.135 | 0.125 / 0.131 | Zipf (3.384) |
| Greek | CBOW | 25,000 | 0.143 / 0.190 | 0.081 / 0.093 | 0.077 / 0.086 | 0.079 / 0.090 | 0.077 / 0.089 | Zipf (3.384) |
| Greek | Skip-gram | 25,000 | 0.143 / 0.190 | 0.097 / 0.120 | 0.097 / 0.120 | 0.097 / 0.120 | 0.097 / 0.121 | Zipf (3.384) |
| Hebrew | 2-gram | 25,000 | 0.204 / 0.230 | 0.051 / 0.026 | 0.077 / 0.056 | 0.063 / 0.039 | 0.074 / 0.051 | Zipf (1.514) |
| Hebrew | 3-gram | 25,000 | 0.204 / 0.230 | 0.053 / 0.027 | 0.080 / 0.060 | 0.065 / 0.040 | 0.075 / 0.052 | Zipf (1.514) |
| Hebrew | CBOW | 25,000 | 0.204 / 0.230 | 0.027 / 0.022 | 0.042 / 0.038 | 0.034 / 0.029 | 0.040 / 0.037 | Zipf (1.514) |
| Hebrew | Skip-gram | 25,000 | 0.204 / 0.230 | 0.040 / 0.039 | 0.050 / 0.051 | 0.045 / 0.045 | 0.050 / 0.051 | Zipf (1.514) |
| Korean | 2-gram | 25,000 | 0.195 / 0.211 | 0.083 / 0.064 | 0.100 / 0.078 | 0.091 / 0.070 | 0.097 / 0.074 | Zipf (0.693) |
| Korean | 3-gram | 25,000 | 0.195 / 0.211 | 0.082 / 0.057 | 0.102 / 0.080 | 0.090 / 0.065 | 0.098 / 0.071 | Zipf (0.693) |
| Korean | CBOW | 25,000 | 0.195 / 0.211 | 0.085 / 0.086 | 0.089 / 0.094 | 0.087 / 0.089 | 0.089 / 0.093 | Zipf (0.693) |
| Korean | Skip-gram | 25,000 | 0.195 / 0.211 | 0.107 / 0.106 | 0.110 / 0.113 | 0.108 / 0.110 | 0.109 / 0.113 | Zipf (0.693) |
| Norwegian | 2-gram | 25,000 | 0.162 / 0.206 | 0.129 / 0.128 | 0.099 / 0.102 | 0.119 / 0.119 | 0.108 / 0.108 | Zipf (3.064) |
| Norwegian | 3-gram | 25,000 | 0.162 / 0.206 | 0.112 / 0.094 | 0.088 / 0.078 | 0.105 / 0.089 | 0.097 / 0.080 | Zipf (3.064) |
| Norwegian | CBOW | 25,000 | 0.162 / 0.206 | 0.061 / 0.068 | 0.061 / 0.065 | 0.061 / 0.067 | 0.061 / 0.066 | Zipf (3.064) |
| Norwegian | Skip-gram | 25,000 | 0.162 / 0.206 | 0.096 / 0.112 | 0.096 / 0.112 | 0.096 / 0.112 | 0.096 / 0.112 | Zipf (3.064) |
| Estonian | 2-gram | 25,000 | 0.213 / 0.237 | 0.106 / 0.073 | 0.121 / 0.077 | 0.113 / 0.075 | 0.119 / 0.073 | Zipf (4.084) |
| Estonian | 3-gram | 25,000 | 0.213 / 0.237 | 0.095 / 0.053 | 0.122 / 0.064 | 0.106 / 0.058 | 0.116 / 0.056 | Zipf (4.084) |
| Estonian | CBOW | 25,000 | 0.213 / 0.237 | 0.134 / 0.131 | 0.135 / 0.137 | 0.134 / 0.134 | 0.135 / 0.137 | Zipf (4.084) |
| Estonian | Skip-gram | 25,000 | 0.213 / 0.237 | 0.140 / 0.148 | 0.141 / 0.151 | 0.140 / 0.149 | 0.141 / 0.151 | Zipf (4.084) |
| Turkish | 2-gram | 25,000 | 0.179 / 0.207 | 0.062 / 0.071 | 0.069 / 0.072 | 0.068 / 0.073 | 0.070 / 0.073 | Zipf (4.643) |
| Turkish | 3-gram | 25,000 | 0.179 / 0.207 | 0.065 / 0.068 | 0.071 / 0.071 | 0.071 / 0.072 | 0.073 / 0.071 | Zipf (4.643) |
| Turkish | CBOW | 25,000 | 0.179 / 0.207 | 0.083 / 0.094 | 0.083 / 0.093 | 0.083 / 0.094 | 0.083 / 0.094 | Zipf (4.643) |
| Turkish | Skip-gram | 25,000 | 0.179 / 0.207 | 0.107 / 0.118 | 0.108 / 0.120 | 0.108 / 0.119 | 0.108 / 0.120 | Zipf (4.643) |

### Phonemes

| Language | Model | Types | Zipf | Piantadosi | Pimentel | RMS | Full-variance UID | Lowest WMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | 2-gram | 25,000 | 0.097 / 0.135 | 0.147 / 0.168 | 0.088 / 0.123 | 0.125 / 0.152 | 0.103 / 0.136 | Zipf (2.502) |
| English | 3-gram | 25,000 | 0.097 / 0.135 | 0.131 / 0.145 | 0.057 / 0.094 | 0.105 / 0.128 | 0.082 / 0.114 | Zipf (2.502) |
| English | CBOW | 25,000 | 0.097 / 0.135 | 0.053 / 0.093 | 0.035 / 0.081 | 0.047 / 0.089 | 0.040 / 0.087 | Zipf (2.502) |
| English | Skip-gram | 25,000 | 0.097 / 0.135 | 0.081 / 0.119 | 0.068 / 0.109 | 0.076 / 0.115 | 0.069 / 0.111 | Zipf (2.502) |
| German | 2-gram | 24,765 | 0.183 / 0.224 | 0.128 / 0.133 | 0.057 / 0.081 | 0.100 / 0.113 | 0.072 / 0.093 | Zipf (3.018) |
| German | 3-gram | 24,765 | 0.183 / 0.224 | 0.077 / 0.058 | 0.010 / 0.018 | 0.053 / 0.043 | 0.031 / 0.032 | Zipf (3.018) |
| German | CBOW | 24,765 | 0.183 / 0.224 | 0.019 / 0.021 | 0.009 / 0.026 | 0.015 / 0.023 | 0.011 / 0.027 | Zipf (3.018) |
| German | Skip-gram | 24,765 | 0.183 / 0.224 | 0.080 / 0.092 | 0.068 / 0.089 | 0.075 / 0.091 | 0.069 / 0.091 | Zipf (3.018) |
| Spanish | 2-gram | 25,000 | 0.088 / 0.132 | 0.022 / 0.044 | -0.027 / 0.007 | 0.004 / 0.029 | -0.014 / 0.018 | Zipf (3.070) |
| Spanish | 3-gram | 25,000 | 0.088 / 0.132 | 0.045 / 0.060 | -0.033 / -0.004 | 0.016 / 0.036 | -0.008 / 0.019 | Zipf (3.070) |
| Spanish | CBOW | 25,000 | 0.088 / 0.132 | -0.033 / -0.002 | -0.061 / -0.026 | -0.044 / -0.012 | -0.054 / -0.017 | Zipf (3.070) |
| Spanish | Skip-gram | 25,000 | 0.088 / 0.132 | 0.004 / 0.037 | -0.017 / 0.020 | -0.005 / 0.030 | -0.015 / 0.023 | Zipf (3.070) |
| Russian | 2-gram | 25,000 | 0.155 / 0.197 | 0.096 / 0.096 | 0.090 / 0.103 | 0.096 / 0.100 | 0.093 / 0.103 | Zipf (4.722) |
| Russian | 3-gram | 25,000 | 0.155 / 0.197 | 0.077 / 0.073 | 0.086 / 0.098 | 0.082 / 0.083 | 0.085 / 0.091 | Zipf (4.722) |
| Russian | CBOW | 25,000 | 0.155 / 0.197 | 0.059 / 0.066 | 0.066 / 0.080 | 0.062 / 0.072 | 0.065 / 0.077 | Zipf (4.722) |
| Russian | Skip-gram | 25,000 | 0.155 / 0.197 | 0.066 / 0.075 | 0.069 / 0.084 | 0.068 / 0.080 | 0.069 / 0.084 | Zipf (4.722) |
| Italian | 2-gram | 24,931 | 0.109 / 0.153 | 0.053 / 0.074 | 0.005 / 0.035 | 0.035 / 0.059 | 0.016 / 0.046 | Zipf (3.267) |
| Italian | 3-gram | 24,931 | 0.109 / 0.153 | 0.065 / 0.079 | -0.008 / 0.019 | 0.040 / 0.058 | 0.015 / 0.040 | Zipf (3.267) |
| Italian | CBOW | 24,931 | 0.109 / 0.153 | -0.004 / 0.024 | -0.027 / 0.004 | -0.011 / 0.016 | -0.021 / 0.011 | Zipf (3.267) |
| Italian | Skip-gram | 24,931 | 0.109 / 0.153 | 0.030 / 0.061 | 0.013 / 0.048 | 0.023 / 0.056 | 0.015 / 0.050 | Zipf (3.267) |
| Dutch | 2-gram | 24,961 | 0.133 / 0.178 | 0.142 / 0.153 | 0.079 / 0.102 | 0.120 / 0.134 | 0.096 / 0.116 | Zipf (2.700) |
| Dutch | 3-gram | 24,961 | 0.133 / 0.178 | 0.124 / 0.124 | 0.055 / 0.072 | 0.101 / 0.106 | 0.079 / 0.091 | Zipf (2.700) |
| Dutch | CBOW | 24,961 | 0.133 / 0.178 | 0.063 / 0.080 | 0.049 / 0.068 | 0.058 / 0.076 | 0.053 / 0.073 | Zipf (2.700) |
| Dutch | Skip-gram | 24,961 | 0.133 / 0.178 | 0.108 / 0.130 | 0.098 / 0.123 | 0.104 / 0.127 | 0.099 / 0.124 | Zipf (2.700) |
| Finnish | 2-gram | 25,000 | 0.180 / 0.200 | 0.056 / 0.033 | 0.072 / 0.049 | 0.064 / 0.040 | 0.070 / 0.045 | Zipf (4.464) |
| Finnish | 3-gram | 25,000 | 0.180 / 0.200 | 0.044 / 0.015 | 0.072 / 0.048 | 0.056 / 0.027 | 0.066 / 0.037 | Zipf (4.464) |
| Finnish | CBOW | 25,000 | 0.180 / 0.200 | 0.062 / 0.033 | 0.074 / 0.054 | 0.067 / 0.041 | 0.073 / 0.050 | Zipf (4.464) |
| Finnish | Skip-gram | 25,000 | 0.180 / 0.200 | 0.077 / 0.051 | 0.084 / 0.063 | 0.080 / 0.057 | 0.084 / 0.062 | Zipf (4.464) |
| Greek | 2-gram | 25,000 | 0.137 / 0.182 | 0.149 / 0.159 | 0.133 / 0.146 | 0.145 / 0.156 | 0.139 / 0.152 | Zipf (3.216) |
| Greek | 3-gram | 25,000 | 0.137 / 0.182 | 0.141 / 0.143 | 0.128 / 0.135 | 0.138 / 0.143 | 0.134 / 0.139 | Zipf (3.216) |
| Greek | CBOW | 25,000 | 0.137 / 0.182 | 0.085 / 0.097 | 0.081 / 0.090 | 0.083 / 0.094 | 0.082 / 0.093 | Zipf (3.216) |
| Greek | Skip-gram | 25,000 | 0.137 / 0.182 | 0.100 / 0.123 | 0.100 / 0.123 | 0.100 / 0.123 | 0.100 / 0.124 | Zipf (3.216) |
| Hebrew | 2-gram | 25,000 | 0.191 / 0.218 | 0.053 / 0.031 | 0.074 / 0.056 | 0.063 / 0.043 | 0.072 / 0.052 | Zipf (1.620) |
| Hebrew | 3-gram | 25,000 | 0.191 / 0.218 | 0.055 / 0.032 | 0.077 / 0.059 | 0.065 / 0.043 | 0.073 / 0.053 | Zipf (1.620) |
| Hebrew | CBOW | 25,000 | 0.191 / 0.218 | 0.027 / 0.023 | 0.040 / 0.038 | 0.034 / 0.030 | 0.039 / 0.036 | Zipf (1.620) |
| Hebrew | Skip-gram | 25,000 | 0.191 / 0.218 | 0.040 / 0.040 | 0.049 / 0.050 | 0.045 / 0.045 | 0.049 / 0.050 | Zipf (1.620) |
| Korean | 2-gram | 25,000 | 0.192 / 0.214 | 0.091 / 0.069 | 0.106 / 0.084 | 0.098 / 0.076 | 0.104 / 0.080 | Zipf (4.258) |
| Korean | 3-gram | 25,000 | 0.192 / 0.214 | 0.089 / 0.061 | 0.108 / 0.087 | 0.097 / 0.070 | 0.105 / 0.078 | Zipf (4.258) |
| Korean | CBOW | 25,000 | 0.192 / 0.214 | 0.101 / 0.096 | 0.104 / 0.106 | 0.102 / 0.100 | 0.104 / 0.105 | Zipf (4.258) |
| Korean | Skip-gram | 25,000 | 0.192 / 0.214 | 0.118 / 0.114 | 0.120 / 0.122 | 0.119 / 0.118 | 0.120 / 0.122 | Zipf (4.258) |
| Norwegian | 2-gram | 24,999 | 0.163 / 0.207 | 0.133 / 0.131 | 0.104 / 0.106 | 0.124 / 0.123 | 0.113 / 0.111 | Zipf (2.871) |
| Norwegian | 3-gram | 24,999 | 0.163 / 0.207 | 0.116 / 0.098 | 0.092 / 0.082 | 0.110 / 0.093 | 0.102 / 0.084 | Zipf (2.871) |
| Norwegian | CBOW | 24,999 | 0.163 / 0.207 | 0.068 / 0.075 | 0.068 / 0.071 | 0.068 / 0.074 | 0.068 / 0.072 | Zipf (2.871) |
| Norwegian | Skip-gram | 24,999 | 0.163 / 0.207 | 0.102 / 0.117 | 0.102 / 0.117 | 0.102 / 0.117 | 0.102 / 0.117 | Zipf (2.871) |
| Estonian | 2-gram | 25,000 | 0.212 / 0.235 | 0.107 / 0.074 | 0.122 / 0.078 | 0.114 / 0.076 | 0.120 / 0.074 | Zipf (3.739) |
| Estonian | 3-gram | 25,000 | 0.212 / 0.235 | 0.097 / 0.056 | 0.123 / 0.067 | 0.107 / 0.060 | 0.117 / 0.059 | Zipf (3.739) |
| Estonian | CBOW | 25,000 | 0.212 / 0.235 | 0.133 / 0.131 | 0.134 / 0.137 | 0.134 / 0.134 | 0.134 / 0.136 | Zipf (3.739) |
| Estonian | Skip-gram | 25,000 | 0.212 / 0.235 | 0.139 / 0.147 | 0.140 / 0.151 | 0.140 / 0.149 | 0.140 / 0.151 | Zipf (3.739) |
| Turkish | 2-gram | 25,000 | 0.178 / 0.208 | 0.064 / 0.073 | 0.070 / 0.074 | 0.070 / 0.076 | 0.072 / 0.075 | Zipf (4.506) |
| Turkish | 3-gram | 25,000 | 0.178 / 0.208 | 0.067 / 0.070 | 0.072 / 0.073 | 0.072 / 0.074 | 0.074 / 0.073 | Zipf (4.506) |
| Turkish | CBOW | 25,000 | 0.178 / 0.208 | 0.084 / 0.095 | 0.084 / 0.095 | 0.084 / 0.095 | 0.084 / 0.095 | Zipf (4.506) |
| Turkish | Skip-gram | 25,000 | 0.178 / 0.208 | 0.108 / 0.120 | 0.108 / 0.121 | 0.108 / 0.121 | 0.108 / 0.121 | Zipf (4.506) |

### Summed phone duration

| Language | Model | Types | Zipf | Piantadosi | Pimentel | RMS | Full-variance UID | Lowest WMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| English | 2-gram | 25,000 | 0.115 / 0.154 | 0.146 / 0.168 | 0.097 / 0.134 | 0.128 / 0.156 | 0.110 / 0.144 | Zipf (12,843.767) |
| English | 3-gram | 25,000 | 0.115 / 0.154 | 0.127 / 0.141 | 0.065 / 0.103 | 0.105 / 0.130 | 0.086 / 0.120 | Zipf (12,843.767) |
| English | CBOW | 25,000 | 0.115 / 0.154 | 0.060 / 0.100 | 0.047 / 0.095 | 0.056 / 0.099 | 0.051 / 0.099 | Zipf (12,843.767) |
| English | Skip-gram | 25,000 | 0.115 / 0.154 | 0.089 / 0.127 | 0.079 / 0.122 | 0.085 / 0.125 | 0.080 / 0.123 | Zipf (12,843.767) |
| German | 2-gram | 24,764 | 0.191 / 0.224 | 0.112 / 0.113 | 0.049 / 0.068 | 0.087 / 0.095 | 0.062 / 0.079 | Zipf (16,213.987) |
| German | 3-gram | 24,764 | 0.191 / 0.224 | 0.054 / 0.032 | -0.001 / 0.004 | 0.034 / 0.020 | 0.016 / 0.013 | Zipf (16,213.987) |
| German | CBOW | 24,764 | 0.191 / 0.224 | 0.006 / 0.003 | 0.002 / 0.015 | 0.004 / 0.008 | 0.003 / 0.014 | Zipf (16,213.987) |
| German | Skip-gram | 24,764 | 0.191 / 0.224 | 0.066 / 0.072 | 0.057 / 0.075 | 0.062 / 0.074 | 0.058 / 0.076 | Zipf (16,213.987) |
| Spanish | 2-gram | 24,998 | 0.089 / 0.130 | 0.022 / 0.044 | -0.025 / 0.006 | 0.004 / 0.029 | -0.013 / 0.017 | Zipf (16,050.404) |
| Spanish | 3-gram | 24,998 | 0.089 / 0.130 | 0.042 / 0.057 | -0.032 / -0.006 | 0.015 / 0.033 | -0.008 / 0.017 | Zipf (16,050.404) |
| Spanish | CBOW | 24,998 | 0.089 / 0.130 | -0.035 / -0.005 | -0.062 / -0.030 | -0.045 / -0.015 | -0.055 / -0.021 | Zipf (16,050.404) |
| Spanish | Skip-gram | 24,998 | 0.089 / 0.130 | 0.002 / 0.034 | -0.018 / 0.017 | -0.006 / 0.026 | -0.016 / 0.020 | Zipf (16,050.404) |
| Russian | 2-gram | 25,000 | 0.156 / 0.196 | 0.087 / 0.087 | 0.082 / 0.095 | 0.087 / 0.092 | 0.085 / 0.094 | Zipf (18,380.140) |
| Russian | 3-gram | 25,000 | 0.156 / 0.196 | 0.063 / 0.061 | 0.077 / 0.088 | 0.070 / 0.072 | 0.074 / 0.080 | Zipf (18,380.140) |
| Russian | CBOW | 25,000 | 0.156 / 0.196 | 0.054 / 0.060 | 0.063 / 0.075 | 0.058 / 0.066 | 0.061 / 0.072 | Zipf (18,380.140) |
| Russian | Skip-gram | 25,000 | 0.156 / 0.196 | 0.062 / 0.071 | 0.065 / 0.080 | 0.064 / 0.075 | 0.065 / 0.079 | Zipf (18,380.140) |
| Italian | 2-gram | 24,928 | 0.110 / 0.150 | 0.064 / 0.081 | 0.016 / 0.041 | 0.046 / 0.066 | 0.027 / 0.052 | Zipf (16,248.049) |
| Italian | 3-gram | 24,928 | 0.110 / 0.150 | 0.071 / 0.080 | 0.001 / 0.022 | 0.046 / 0.060 | 0.023 / 0.043 | Zipf (16,248.049) |
| Italian | CBOW | 24,928 | 0.110 / 0.150 | 0.007 / 0.029 | -0.015 / 0.009 | -0.001 / 0.022 | -0.010 / 0.016 | Zipf (16,248.049) |
| Italian | Skip-gram | 24,928 | 0.110 / 0.150 | 0.041 / 0.067 | 0.025 / 0.055 | 0.035 / 0.062 | 0.027 / 0.057 | Zipf (16,248.049) |
| Dutch | 2-gram | 24,960 | 0.143 / 0.185 | 0.139 / 0.147 | 0.082 / 0.102 | 0.119 / 0.131 | 0.097 / 0.114 | Zipf (16,883.996) |
| Dutch | 3-gram | 24,960 | 0.143 / 0.185 | 0.117 / 0.116 | 0.056 / 0.070 | 0.097 / 0.100 | 0.078 / 0.087 | Zipf (16,883.996) |
| Dutch | CBOW | 24,960 | 0.143 / 0.185 | 0.064 / 0.078 | 0.052 / 0.069 | 0.060 / 0.075 | 0.055 / 0.074 | Zipf (16,883.996) |
| Dutch | Skip-gram | 24,960 | 0.143 / 0.185 | 0.109 / 0.128 | 0.101 / 0.123 | 0.106 / 0.127 | 0.102 / 0.125 | Zipf (16,883.996) |
| Finnish | 2-gram | 25,000 | 0.165 / 0.185 | 0.051 / 0.028 | 0.063 / 0.040 | 0.058 / 0.033 | 0.062 / 0.037 | Zipf (30,795.663) |
| Finnish | 3-gram | 25,000 | 0.165 / 0.185 | 0.040 / 0.012 | 0.064 / 0.040 | 0.050 / 0.022 | 0.058 / 0.031 | Zipf (30,795.663) |
| Finnish | CBOW | 25,000 | 0.165 / 0.185 | 0.052 / 0.022 | 0.065 / 0.043 | 0.058 / 0.030 | 0.063 / 0.039 | Zipf (30,795.663) |
| Finnish | Skip-gram | 25,000 | 0.165 / 0.185 | 0.067 / 0.040 | 0.074 / 0.052 | 0.070 / 0.045 | 0.073 / 0.051 | Zipf (30,795.663) |
| Greek | 2-gram | 25,000 | 0.141 / 0.187 | 0.136 / 0.148 | 0.122 / 0.137 | 0.133 / 0.146 | 0.127 / 0.142 | Zipf (18,145.532) |
| Greek | 3-gram | 25,000 | 0.141 / 0.187 | 0.127 / 0.131 | 0.117 / 0.124 | 0.126 / 0.131 | 0.122 / 0.129 | Zipf (18,145.532) |
| Greek | CBOW | 25,000 | 0.141 / 0.187 | 0.074 / 0.087 | 0.070 / 0.080 | 0.072 / 0.084 | 0.071 / 0.084 | Zipf (18,145.532) |
| Greek | Skip-gram | 25,000 | 0.141 / 0.187 | 0.089 / 0.113 | 0.089 / 0.114 | 0.089 / 0.114 | 0.089 / 0.115 | Zipf (18,145.532) |
| Hebrew | 2-gram | 25,000 | 0.169 / 0.191 | 0.036 / 0.019 | 0.059 / 0.043 | 0.047 / 0.030 | 0.056 / 0.039 | Zipf (16,986.519) |
| Hebrew | 3-gram | 25,000 | 0.169 / 0.191 | 0.039 / 0.021 | 0.061 / 0.046 | 0.050 / 0.032 | 0.058 / 0.040 | Zipf (16,986.519) |
| Hebrew | CBOW | 25,000 | 0.169 / 0.191 | 0.019 / 0.017 | 0.030 / 0.028 | 0.024 / 0.022 | 0.029 / 0.027 | Zipf (16,986.519) |
| Hebrew | Skip-gram | 25,000 | 0.169 / 0.191 | 0.027 / 0.029 | 0.035 / 0.038 | 0.031 / 0.033 | 0.035 / 0.038 | Zipf (16,986.519) |
| Korean | 2-gram | 25,000 | 0.190 / 0.212 | 0.088 / 0.066 | 0.105 / 0.082 | 0.096 / 0.073 | 0.103 / 0.077 | Zipf (31,306.332) |
| Korean | 3-gram | 25,000 | 0.190 / 0.212 | 0.087 / 0.057 | 0.107 / 0.084 | 0.096 / 0.067 | 0.103 / 0.075 | Zipf (31,306.332) |
| Korean | CBOW | 25,000 | 0.190 / 0.212 | 0.098 / 0.093 | 0.102 / 0.103 | 0.100 / 0.097 | 0.102 / 0.102 | Zipf (31,306.332) |
| Korean | Skip-gram | 25,000 | 0.190 / 0.212 | 0.116 / 0.112 | 0.119 / 0.119 | 0.117 / 0.115 | 0.119 / 0.119 | Zipf (31,306.332) |
| Norwegian | 2-gram | 24,999 | 0.182 / 0.220 | 0.137 / 0.131 | 0.115 / 0.112 | 0.130 / 0.125 | 0.122 / 0.116 | Zipf (16,035.990) |
| Norwegian | 3-gram | 24,999 | 0.182 / 0.220 | 0.117 / 0.097 | 0.102 / 0.087 | 0.113 / 0.094 | 0.109 / 0.087 | Zipf (16,035.990) |
| Norwegian | CBOW | 24,999 | 0.182 / 0.220 | 0.083 / 0.085 | 0.082 / 0.082 | 0.083 / 0.084 | 0.082 / 0.083 | Zipf (16,035.990) |
| Norwegian | Skip-gram | 24,999 | 0.182 / 0.220 | 0.116 / 0.125 | 0.117 / 0.127 | 0.116 / 0.126 | 0.117 / 0.127 | Zipf (16,035.990) |
| Estonian | 2-gram | 24,996 | 0.198 / 0.220 | 0.097 / 0.063 | 0.112 / 0.067 | 0.104 / 0.065 | 0.110 / 0.063 | Zipf (26,080.099) |
| Estonian | 3-gram | 24,996 | 0.198 / 0.220 | 0.087 / 0.043 | 0.113 / 0.056 | 0.097 / 0.048 | 0.107 / 0.047 | Zipf (26,080.099) |
| Estonian | CBOW | 24,996 | 0.198 / 0.220 | 0.124 / 0.119 | 0.125 / 0.124 | 0.124 / 0.122 | 0.125 / 0.124 | Zipf (26,080.099) |
| Estonian | Skip-gram | 24,996 | 0.198 / 0.220 | 0.129 / 0.134 | 0.129 / 0.138 | 0.129 / 0.136 | 0.129 / 0.138 | Zipf (26,080.099) |
| Turkish | 2-gram | 24,623 | 0.172 / 0.200 | 0.063 / 0.074 | 0.068 / 0.072 | 0.068 / 0.075 | 0.070 / 0.074 | Zipf (33,287.683) |
| Turkish | 3-gram | 24,623 | 0.172 / 0.200 | 0.066 / 0.071 | 0.070 / 0.072 | 0.071 / 0.073 | 0.072 / 0.072 | Zipf (33,287.683) |
| Turkish | CBOW | 24,623 | 0.172 / 0.200 | 0.081 / 0.092 | 0.081 / 0.092 | 0.081 / 0.093 | 0.081 / 0.092 | Zipf (33,287.683) |
| Turkish | Skip-gram | 24,623 | 0.172 / 0.200 | 0.104 / 0.116 | 0.104 / 0.117 | 0.104 / 0.117 | 0.104 / 0.117 | Zipf (33,287.683) |

### Type coverage

| Language | Types | Phoneme counts | Duration sums | Known neural targets |
| --- | ---: | ---: | ---: | ---: |
| English | 25,000 | 25,000 | 25,000 | 25,000 |
| German | 25,000 | 24,765 | 24,764 | 25,000 |
| Spanish | 25,000 | 25,000 | 24,998 | 25,000 |
| Russian | 25,000 | 25,000 | 25,000 | 25,000 |
| Italian | 25,000 | 24,931 | 24,928 | 25,000 |
| Dutch | 25,000 | 24,961 | 24,960 | 25,000 |
| Finnish | 25,000 | 25,000 | 25,000 | 25,000 |
| Greek | 25,000 | 25,000 | 25,000 | 25,000 |
| Hebrew | 25,000 | 25,000 | 25,000 | 25,000 |
| Korean | 25,000 | 25,000 | 25,000 | 25,000 |
| Norwegian | 25,000 | 24,999 | 24,999 | 25,000 |
| Estonian | 25,000 | 25,000 | 24,996 | 25,000 |
| Turkish | 25,000 | 25,000 | 24,623 | 25,000 |

[Non-English voice phone means and observation counts](phone_means.csv)

## Methods

- Buckeye uses the original speaker partitions and matching rule (alphabetic forms with all three length measures and at least two held-out tokens). Both n-grams use the original Kneser–Ney implementation, which pools training singletons into its unknown category. The neural models retain training singletons and train for ten passes on each split. The `known_all_targets` sensitivity keeps only types known to every model. Buckeye durations sum the mean phone intervals estimated from the split’s training-speaker annotations.
- Wiki40B uses the previous full train and test exports from Google’s pinned Hugging Face revision `06bfe584d8193cf58f79c6354ecc2a2b94a7deea` and the previous 25,000 ranked alphabetic evaluation types per language. The 2-grams and 3-grams use KenLM modified Kneser–Ney. The 3-gram scores were reused from the prior full-split run. Each neural model trains for one pass over each full training export. Encoded token counts in the coverage CSV include article boundaries. The pinned Russian test split yields 15,824,161 scored whitespace words. Pimentel et al. report 31,624,777 evaluation tokens for Russian in Table 1. [Paper](https://aclanthology.org/2023.emnlp-main.137/)
- CBOW averages the embeddings of up to two preceding words. Skip-gram fits both one-step and two-step forward targets and averages their normalized target probabilities at test time. Both models use 96-dimensional input embeddings, adaptive softmax, and a training vocabulary of up to 65,534 word types plus boundary and unknown symbols. Training uses AdamW, seed 42, a learning rate declining from 0.004 toward 0.0004, and batch sizes of 2,048 encoded positions for Buckeye and 32,768 for Wiki40B. Context resets at each Buckeye speech segment or Wiki40B article. The `known_neural_target` rows exclude unknown target types for all models. Unknown context words can still occur.
- Letters are Unicode code points for Wiki40B. English Wiki40B uses the previous canonical-pronunciation counts and sums the supplied figure’s timings where possible, with Buckeye-derived means for the remaining covered phones. For the other twelve languages, phonemizer and eSpeak-NG provide canonical segment counts. Timing is a synthetic voice estimate. At 175 words per minute, onset intervals of 5 to 350 ms were sampled from up to 16,384 frequent alphabetic training types per language. Only aligned canonical and synthesized sequences contributed phone means. Alignment restores length marks and groups detached secondary-articulation events. Duration sums require a mean for every phone in a type. Cross-language WMSE for durations depends on each voice’s timing scale.
- With held-out surprisal $s=-\log_2 P(w\mid c)$, $\mu_w=E[s\mid w]$ and $m_w=E[s^2\mid w]$. The predictors are add-one training-frequency surprisal (Zipf), $\mu_w$ (Piantadosi), $m_w/\mu_w$ (Pimentel), $\sqrt{m_w}$ (RMS), and the positive length solution minimizing the token-weighted variance of $s/\ell_w$ under the reference throughput constraint. The UID solve was checked against its KKT residual, throughput, and feasible benchmark on each matched sample.
- Confidence intervals use 199 paired word-type bootstrap replicates with fixed predictors. The CSV also gives disjoint-calibration-type WMSE. Neural lexical bit rates include a pooled unknown category, so they are most directly comparable between CBOW and skip-gram.

[Pimentel et al. (2023)](https://aclanthology.org/2023.emnlp-main.137/) · [Mikolov et al. (2013)](https://arxiv.org/abs/1301.3781) · [Google Wiki40B](https://huggingface.co/datasets/google/wiki40b)
