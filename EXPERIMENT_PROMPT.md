# Full implementation prompt: Buckeye word-length optimality study

You are a research engineer and computational linguist. Build and **run**, if the local environment and my Buckeye Speech Corpus files permit, a reproducible English-only experiment comparing Zipf (expected code length), Piantadosi et al. (2011), Pimentel et al. (2023), and the derived UID and symbol-position-weighted variants. Produce complete runnable Python source code, cached intermediate outputs, tables, plots, and an execution report. Do not stop at a proposal or pseudocode. Do not invent any numerical results. If the corpus or dependencies are not accessible, create the working pipeline and explain exactly what remains to execute; use clearly labeled synthetic data only for unit tests.

**Primary reference for methodological reproduction:** Pimentel et al. (2023), *Revisiting the Optimality of Word Lengths*, https://aclanthology.org/2023.emnlp-main.137/ and released analysis code https://github.com/tpimentelms/optimality-of-word-lengths . For the original n-gram comparison, use Piantadosi et al. (2011), *Word Lengths Are Optimized for Efficient Communication*, https://pmc.ncbi.nlm.nih.gov/articles/PMC3048148/ . Consult the actual repositories and papers before implementation. Adapt Pimentel's experimental pipeline to Buckeye speech; never falsely label a necessary adaptation an exact replication.

## 0. Default decisions

- Corpus: my local **Buckeye Corpus of Conversational Speech**, English only, preferably its 2nd release. Discover the files recursively. Do **not** download copyrighted/restricted corpus assets if the local data are present. Native Buckeye commonly contains paired `.words` and `.phones` annotation files, time-aligned audio, and other speaker metadata. Inspect the actual layout and format, and validate parsing against examples. Keep track of speaker, interview, recording, and token timestamps. Use native labels where available.
- Transformer: Hugging Face `distilbert/distilgpt2` (DistilGPT2, 6 layers, hidden size 768, 12 attention heads, ~82M parameters), with the exact model revision, tokenizer revision, and installed library versions recorded. It is a **pretrained, open-source model**, not the custom-trained 6-layer, 512-hidden-size transformer used by Pimentel. Report this distinction and potential training-data overlap. No need to train a large transformer from scratch. Use `model.eval()` and no gradients. Its 1024-token maximum is a maximum; use at most the last 512 subword tokens as the primary context to parallel Pimentel's 512-token window, with 1024 as optional sensitivity check.
- Classical n-grams: train 2-, 3-, and 4-gram **word-level** conditional language models following Piantadosi's order choices. Fit each model on the training speakers only; handle unseen n-grams with a documented smoothing method (prefer modified Kneser–Ney when available, otherwise a properly normalized, validated backoff estimator). No infinite surprisal, hard-coded arbitrary epsilon, or test-set count leakage. Save order-by-order perplexity and coverage diagnostics. Optionally also compute their literal unsmoothed estimator with explicit exclusion rules as a historically oriented sensitivity analysis, not the sole result.
- Main lexical evaluation: alphabetic orthographic types only, lowercased, and frequency-ranked as in Pimentel. **Buckeye is much smaller than Wiki40B**. Report available type/token counts; use up to 25,000 eligible word types, with 10k and all-eligible robustness subsets only if those cutoffs exist. Do not fabricate 25k eligible types. Report several minimum held-out occurrence thresholds to assess stability, including thresholds such as 2, 5, 10 and 20 if feasible.
- Length outcomes: (1) orthographic **letters**, (2) **canonical dictionary phoneme count**, and (3) **sum of corpus-estimated mean duration of the canonical phonemes**, in milliseconds. Add (4) measured **actual duration of Buckeye word occurrences**, summarized by word type, as an explicitly secondary measure. Never conflate a lexical duration proxy with actually observed word duration.
- Main metrics exactly as Pimentel: per-type unweighted Spearman, per-type unweighted Pearson, and **word-frequency-weighted MSE** using a separate fitted multiplicative coefficient with **no intercept**. Additionally report held-out-type calibrated WMSE as a clearly labeled methodological improvement; do not replace the Pimentel-style in-sample calibration silently.
- Primary analysis should compare five distinct relative-length predictions, but compute and retain every mathematically listed formulation and their objective values.
- Random-capacity models assume an independent positive random variable R; no observed capacity dataset is supplied, so these are theoretical formula variants, equivalent up to positive scaling in current metrics. Do not fabricate R observations.
- Use `seed=42` wherever randomness is introduced, and save a machine-readable configuration and environment manifest.

## 1. Data representation, preprocessing and disjoint splits

Each eligible **word occurrence** i has fields: unique token id; speaker id; recording and interview ids; start and end timestamps (seconds); original orthography; normalized lexical word type `w_i`; preceding word context `c_i` restricted to the current speaker's coherent speech stream; optionally Buckeye's surface phonetic transcription and token-level POS; `word_duration_ms` if valid; split assignment; and flags for exclusion reasons. Context must never cross recording, sentence, speaker, interview-turn, or transcript boundaries improperly. Do not treat interviewer speech or nonverbal vocalizations as ordinary lexical words.

Inspect `.words`/`.phones` metadata for non-speech annotations (silences, laughter, interviewer speech, truncated forms, hesitations, repairs, unintelligible tokens, transcription artifacts). Make a documented primary filtering rule based on Pimentel's alphabet-only convention, with all-word and no-punctuation variants where defensible. Define whether contractions and fillers are included; save exclusions and counts. Lowercase consistently, but retain raw strings. Preserve words' actual time order.

Split **by speaker**, not by randomly chosen word tokens, to prevent within-speaker overlap. Use a seeded fixed speaker partition of ~70% train / 15% validation / 15% test, recording speaker ids. As a robustness check repeat with alternate speaker splits or cross-validation, especially since Buckeye has only ~40 speakers. Calculate unigram probabilities and fit n-gram models on training speakers only; compute contextual surprisals of held-out occurrences on test speakers only. The pretrained transformer does not see these splits during its external pretraining, so explicitly acknowledge that distinction and unknown pretraining overlap.

Distinguish the language-model training distribution from the empirical test-occurrence distribution. For a vocabulary V of evaluated types, define `p_w = n_w / sum_{v in V} n_v` for word-weighted evaluations and UID optimization **after specifying V**. For Zipf, estimate `q_train(w)` from *training* counts with a documented smoothing or OOV treatment, not from the held-out target outcomes. Save both training and test frequencies; never substitute one for the other silently. For analyses over a test subset, use normalized test frequencies as the weighting p, and clearly explain that this is the conditional distribution given membership in that subset. Where feasible run a broader-vocabulary UID optimization and evaluate the filtered subset separately because its lengths are coupled globally.

## 2. Contextual word surprisal: rigorous complete-word scoring

For each test word occurrence (w_i,c_i) and each LM, define contextual surprisal in **bits**:

`s_i = -log2 q(w_i | c_i)`.

A word is a **complete lexical word**, not a single subword token. For the n-gram models, calculate its normalized conditional probability with the chosen n-gram order and correct start-of-utterance boundary symbols.

For DistilGPT2, score the complete observed word using autoregressive cross-entropy: sum negative log2 conditional probabilities of **all** subword tokens assigned to that word. GPT-2 uses byte-level BPE, and word-starting spaces may be part of the first BPE token. Concatenate transcript text with deterministic normalization, tokenize with offset mappings, record exact token-to-word alignment, and test that all included text bytes/characters are accounted for with no duplication. Define how whitespace and punctuation tokens are attributed and how word endings are handled. The simple sum of BPE token surprisals can be a tokenization-dependent operational proxy rather than the exact marginal probability of a lexical word; flag this caveat. If the BPE tokenizer crosses word boundaries, do not naively allocate tokens without verifying offsets. Use previous context only, never future words or current-word continuations to score the first token, and reset at proper transcript boundaries. Batch/stream with an overlap window that does not double count tokens. Validate the scoring with a short manually computed example and a shifted-logit test. Report the fraction of occurrences with valid complete-word surprisal.

Save `occurrences_scored.parquet` with fields `word`, `speaker`, `recording`, `split`, `s_bits`, `lm_id`, and relevant timing/annotation fields.

For a word type w with `n_w` **held-out test occurrences** scored by the given LM, estimate:

`mu_w = (1/n_w) * sum_{i:w_i=w} s_i`

`m_w = (1/n_w) * sum_{i:w_i=w} s_i**2`

`sigma2_w = m_w - mu_w**2`

Use the population moment estimator (not Bessel-corrected variance) because the theoretical formula uses E[S^2]. Store `n_w`, mean, second moment, variance, quantiles and outlier diagnostics. `mu_w > 0` and `m_w >= mu_w**2` are required for formulas involving division; handle degenerate values explicitly, without arbitrary silent replacement. The theoretical source distribution uses `p(w,c)`; the estimated LM `q` supplies surprisal, so `H = sum p_w mu_w` is model cross-entropy rather than necessarily true conditional entropy.

Calculate `H = sum_w p_w mu_w` and `T = sum_w p_w sqrt(m_w)` **separately for each LM and precisely defined vocabulary**.

## 3. Word-length outcomes (three primary; one supplementary)

**Outcome 1: letters.** Count characters in the normalized alphabetic orthographic word type, not UTF-8 bytes or BPE tokens. Use only alphabetic strings in the main analysis and make Unicode/case/diacritic handling reproducible.

**Outcome 2: canonical phonemes.** Use a pinned version of the CMU Pronouncing Dictionary or Buckeye's canonical dictionary-pronunciation tier where it is explicitly defined. Prefer Buckeye canonical lexical pronunciations when consistently present; otherwise use CMUDict. Select one deterministic pronunciation per type (CMUDict first entry in the default run); record alternative pronunciations and sensitivity analyses. Strip ARPAbet numeric stress suffixes before phone counting, but do not merge different segment identities. Record the count of words covered, absent, or ambiguous, and use a common intersection of eligible words across all three outcomes for the primary head-to-head comparison. Preserve a matched alternate analysis restricted to well-covered forms.

**Outcome 3: canonical phoneme duration-sum proxy.** Derive a per-phone mean duration **empirically from the supplied Buckeye `.phones` time alignments**, because these data are directly available. Compute duration of an observed segment as `(end_time - start_time) * 1000` milliseconds, with intervals and labels verified against source annotation conventions. Exclude silence, noise, interviewer turns, transcription artifacts, invalid boundaries, and implausible interval values using explicit thresholds; report counts and sensitivity to trimming and robust means. Estimate phone means **from the training speakers only** (no shared test phone data) and output `phone_duration_means.csv` with raw label, number of intervals, mean, median, standard deviation, filtering, and corpus provenance. An initial local extractor, `compute_buckeye_phone_durations.py`, may be provided, but inspect its assumptions and adapt it to the exact Buckeye version.

CRITICAL: Buckeye surface-phone symbols and canonical CMUDict ARPAbet symbols are not guaranteed to match. Create a documented, reviewed mapping table `canonical_to_buckeye_phones.csv`. Many-to-one mappings must be justified; reject unresolved mappings instead of treating unrecognized phones as zero milliseconds. Prefer extracting durations at the canonical-phoneme level through a validated alignment when possible; Buckeye's surface realizations can be reduced or deleted and are not equivalent to canonical phonemes. Report mapping coverage and consider a dictionary-aligned duration estimate as a sensitivity test.

For a lexical type w with selected canonical phoneme sequence `(phi_1,...,phi_k)`, define:

`letter_length_w = number of alphabetic letters`

`phoneme_count_w = k`

`duration_sum_ms_w = sum_{j=1}^k mean_duration_ms(phi_j)`.

The third quantity is an **expected length proxy for a canonical phone sequence**. It is NOT the observed duration of the word in context; nor does it capture stress, phone position, coarticulation, speaking rate, or conditional shortening. Do not claim it does. Save `word_lengths.csv` with all three outcomes and pronunciation/mapping provenance.

**Supplementary outcome 4: measured word duration.** From `.words`, compute each valid test occurrence's `(word_end - word_begin)*1000`; aggregate means/medians by lexical type. Exclude overlap and invalid labels; optionally analyze speaker-normalized duration. This is a useful contrast for context-dependent phonetic reduction, but must be reported separately from lexical wordform optimization.

## 4. All theoretical models

Definitions: `p_w` = word-occurrence probability in the defined analysis distribution; `L_w > 0` = theoretical optimized word length in the chosen measurement unit; `ell_w` = observed chosen length outcome; `mu_w` = conditional mean word surprisal in bits; `m_w` = conditional second moment in bits^2; `sigma2_w = m_w - mu_w^2`; `H = sum p_w mu_w`; `T = sum p_w sqrt(m_w)`; `r > 0` = desired information rate in bits per chosen length unit; `Rbar = E[R]` when relevant. For different length outcomes (letters, phones, milliseconds), r must have corresponding units. Constant r is unobserved here and must not be invented.

Define word-expectation as `E_word[f] = sum_{w,c} p(w,c) f(w,c)`.

For *candidate* optimized lengths L define `B(L) = sum_w p_w L_w` and the **candidate-dependent symbol-position distribution** `p_symbol,L(w,c) = p(w,c)*L_w/B(L)`. Thus `E_symbol[S/L] = H/B(L)`. For duration outcome, "symbol-position weighting" is mathematically **signal-time weighting** (milliseconds), not literal equiprobable phoneme identity. Explain this distinction.

**A. Zipf (word-weighted expected code length).** Optimize `E_word[L]` subject to an appropriate uniquely decodable code constraint. Classical real-valued optimum: `L_zipf(w) = -log_K(p_w)` for code alphabet size K; relative prediction `f_zipf(w) = -log2(q_train(w))`, with documented probability smoothing. True integral K-ary Huffman lengths are an optional separate sensitivity check, not equal in general to real-valued lengths; character alphabet size and plausible phonotactics are not simply K for phonemes or time.

**B. Piantadosi (word-weighted Jensen lower bound).** Objective `sum_w p_w * (mu_w/L_w-r)^2`. Optimum `L(w)=mu_w/r`; relative predictor `f_pianta=mu_w`.

**C. Pimentel (word-weighted).** Objective `E_word[(S/L-r)^2]`; optimum `L(w)=m_w/(r*mu_w)`; relative predictor `f_pimentel=m_w/mu_w`.

**D. Pimentel random R (word-weighted).** Objective `E_word,R[(S/L-R)^2]`. General optimum `L(w)=m_w/E[S*R|W=w]` when denominator positive. Under **independence** from word/context/surprisal: `L(w)=m_w/(Rbar*mu_w)`. With no empirical R measurements this is identical to model C up to scaling: DO NOT invent R or treat it as an independently distinguishable empirical model.

**E. Occurrence-weighted full-variance UID with fixed aggregate throughput.** Optimize:

`min_{L_w>0} Var_word(S_W/L_W)` subject to `H / sum_w(p_w L_w) = r`.

Equivalently define `B=H/r`, and inverse lengths `x_w=1/L_w`. The objective is:

`J(x)=sum_w p_w*m_w*x_w^2 - (sum_w p_w*mu_w*x_w)^2 = x.T @ Q @ x`,

where `Q=diag(p_w*m_w)-outer(p_w*mu_w,p_w*mu_w)` is PSD. The exact length equality `sum p_w/x_w=B` yields a nonconvex level set in x, but it has the same optimal value as this convex program:

`min_{x_w>0} x.T @ Q @ x`, subject to `sum_w p_w/x_w <= B`.

Why equivalence holds: if the inequality has slack, rescale x downward to make the equality tight and weakly decrease the nonnegative homogeneous degree-2 objective. Solve with CVXPY/Clarabel (or reliable alternative); for large vocabularies use matrix-free convex objective, e.g. `sum p*sigma2*x^2 + sum p*(mu*x-A)^2`, `A=sum p*mu*x`, rather than forming a dense Q. Verify primal feasibility, full variance from per-occurrence observations/moments, and solver status; rescale to satisfy the EXACT original aggregate-rate equality. The solution has coupled word lengths and is generally not `m_w**(1/3)`. Normalize `r` to a declared positive reference such as 1 for scale-invariant experiments and verify ratios are independent of r.

**F. Piantadosi symbol-weighted.** Objective `E_symbol[(mu_W/L_W-r)^2]`. Solution `L(w)=mu_w/r`, identical to B.

**G. Pimentel symbol-weighted.** Objective `E_symbol[(S/L-r)^2]`. Solution `L(w)=[T/(r*H)]*sqrt(m_w)`. Relative predictor `f_rms=sqrt(m_w)`.

**H. Pimentel independent random R, symbol-weighted.** Objective `E_symbol,R[(S/L-R)^2]`. Solution `L(w)=[T/(Rbar*H)]*sqrt(m_w)`. Same relative predictor as G. If R is correlated with S or word identity, DO NOT apply the independence simplification.

**I. Symbol-weighted UID full variance under fixed aggregate throughput.** Objective `min Var_symbol(S/L)` subject to `H/B(L)=r`. Because `E_symbol[S/L]=r`, full variance is `sum_w p_w*m_w/(B*L_w)-r^2`. The optimum is `L(w)=[H/(r*T)]*sqrt(m_w)`, the SAME relative prediction as G but different absolute scale.

Calculate all nine formulations where possible, while explicitly listing only **five distinct scale-invariant predictors**: `-log2 q_train(w)`, `mu_w`, `m_w/mu_w`, `sqrt(m_w)`, and the convex UID numerical optimum. Show identical rankings/correlations/scale-fitted MSE for positive rescalings and identify G/H/I as mathematically indistinguishable by these particular metrics. For random R, report equivalence rather than fabricated distinct measurements.

Important: Applying candidate-length optimization to different *observed* outcomes does not change scale-invariant predictors unless the optimization imposes additional constraints; fit separate evaluation scales for each outcome. The UID optimization is over the defined full lexical distribution, not over sampling weights induced by actual observed lengths.

## 5. Replicate Pimentel's evaluation and robustness analyses

Per `LM × outcome × vocabulary/filter × predictor`, compute:

1. **Spearman** correlation between each word type's predictor and its observed length, equally weighting eligible types; report p-values and bootstrap confidence intervals, preserving ties.
2. **Pearson** correlation, equally weighting eligible types; report confidence intervals.
3. **Pimentel-style frequency-weighted MSE**, fitting a **single coefficient with no intercept** on the evaluation vocabulary exactly as in the paper:

`alpha_hat = sum_w(p_w*f_w*ell_w) / sum_w(p_w*f_w*f_w)`;

`WMSE = sum_w p_w*(ell_w-alpha_hat*f_w)**2`.

Fit and evaluate with the same p_w used for the defined vocabulary. For full transparency, also record alpha, unweighted MSE, frequency-weighted Pearson and normalization of p_w. Do not claim WMSE is invariant to additive offsets; it is invariant to positive constant multiplications of predictors because alpha is re-fitted.

4. **Additional honest generalization test:** split eligible word types into disjoint calibration/evaluation sets with stratification by frequency and word length where possible, fit alpha only on calibration types, and report held-out WMSE and its uncertainty. Label this a *deviation* from Pimentel's original protocol. Avoid using test observed lengths to choose hyperparameters or model complexity.

Baseline main filtering: alphabetic words and top 25k **or all available if fewer**, with type counts explicitly reported. Repeat Pimentel's sensitivity checks where feasible: 10k versus all eligible types; alphabet-only vs no-punctuation vs all lexical tokens; transformer subword behavior (full-word probability alternative only if computationally feasible and correctly normalized); language-model quality (comparisons across 2-, 3-, 4-grams and DistilGPT2 and, if affordable, alternative small LMs with known cross-entropies); asymmetry parameter for Pimentel's cost only if time permits. Preserve original main methods and mark any infeasible variation.

**Statistical controls (distinguish actual published designs):** Pimentel mainly runs sensitivity/robustness experiments and standalone predictor comparisons; it does not include all of the controls below in one adjusted regression. Replicate its actual filtering/model-quality/tokenization manipulations; **add**, transparently labeled, Piantadosi-style **partial Spearman and Pearson correlations controlling for unigram surprisal**, and optional part-of-speech stratification if Buckeye labels support it. Evaluate the incremental information of each contextual predictor after controlling for unigram surprisal; this is a distinct question from raw predictive power. Do not describe these additions as controls that Pimentel itself performed.

Compute uncertainty for model comparisons using paired, preferably **speaker-cluster bootstrap** on the underlying occurrence-based estimators (recompute p_w, mu_w, m_w, and the UID optimum in each bootstrap replicate if computationally feasible), and/or an explicitly labeled type bootstrap for fixed-predictor comparisons. Avoid treating individual tokens from the same speaker as independent draws. Declare which uncertainty source each interval covers. Apply multiple-comparison correction where appropriate; report effect sizes, not just p-values. Run split-half checks of `mu_w`, `m_w`, and `m_w/mu_w` for sufficiently frequent types; second moments are sensitive to outlier surprisals.

## 6. Diagnostics and leakage audits

- Validate that `sum_w p_w = 1` within each analysis vocabulary; `m_w >= mu_w**2`; no negative duration; correct word sequence and speaker boundaries.
- DistilGPT2 conditional probabilities must be evaluated at token t using logits from t-1. Unit-test shift correctness with a tiny transcript. No repeated or omitted BPE segments.
- Inspect differences between transcript conventions for written Buckeye and the pretrained model's internet-text distribution. Document spontaneous speech, disfluencies, out-of-vocabulary forms, and orthographic normalization as sources of domain shift.
- Confirm length outcomes refer to the same lexical types in the matched primary analyses. Report dictionary coverage and excluded words by frequency and type.
- Audit phoneme-duration measurements: source phone counts, long-duration outliers, silence/noise labels, phone inventory mapping, speaker heterogeneity. If mappings aren't reliable, report the duration-sum outcome as incomplete rather than fabricate numbers or use an unrelated online phone-duration chart.
- Verify the closed-form Pimentel/Piantadosi optimality equations on synthetic data; confirm `sqrt(m_w)` equivalence between models G/H/I; for deterministic `sigma2_w=0`, all models with fixed aggregate throughput reduce to lengths proportional to mu_w; verify exact throughput equality for E and I; compare E's variance to feasible benchmark assignments.
- Make overall scaling of each candidate predictor explicit; a distinct absolute scale under a known r is different from a distinct relative predictor. Use unit-consistent r for letters vs phonemes vs milliseconds.

## 7. Required files and results

Produce, at minimum:

- `README.md`: one-command reproducible run, paths, resource requirements, caveats.
- `requirements.txt` or pinned environment and `config.yaml`: package versions, model revision, data conventions, thresholds, split seeds.
- `data/occurrences_preprocessed.parquet`: token-level cleaned annotations including speaker/timing.
- `data/occurrences_scored.parquet`: contextual surprisal for all relevant LMs on held-out occurrences.
- `data/phone_duration_means.csv`: empirically measured Buckeye phone averages with counts and QC fields.
- `data/canonical_to_buckeye_phones.csv`: reviewed mapping with ambiguity flags.
- `data/word_lengths.csv`: observed orthographic length, dictionary phone count, canonical phone-duration-sum proxy, and secondary actual-duration outcome, with coverage.
- `data/word_predictors.csv`: one word per LM and vocabulary with train frequency, test frequency, n_w, mu, m, variance, all theoretical predictors, and numerical UID solution.
- `results/metrics.csv`: all experiment conditions and metric values (include n_types, n_tokens, fitting vs test split, and coefficient alpha).
- `results/partial_correlations.csv`: adjusted associations, clearly labeled as supplementary.
- `results/reliability.csv`: split-half reliability and threshold analyses.
- Figures: predictor-vs-length scatterplots, per-LM and per-outcome model rankings with confidence intervals, frequency-bin plots, QC duration histograms, and sensitivity checks.
- `RESULTS.md`: concise objective findings, which models are statistically indistinguishable by scaling, replication differences from Pimentel/Piantadosi, known limitations, and commands needed to re-run.
- Automated tests runnable without the Buckeye data using synthetic fixture files, including minimal `.phones` examples.

For every reported result, specify the corpus subset, vocabulary size, length measure, LM, and metric. Compare the same five relative predictors on the same matched word types for a given condition.

Start by inspecting local files and reference repositories. Then build and execute the pipeline phase by phase, testing each stage. Do not ask me for information already present in the corpus or papers. When a source or necessary mapping is truly unavailable, report the blocker and complete every other feasible stage.
