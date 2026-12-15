# Wiki40B trigrams for Pimentel’s remaining languages

The RunPod working directory is **/workspace/pimentel-english/multilingual**. The run covers German, Greek, Spanish, Estonian, Finnish, Hebrew, Italian, Korean, Dutch, Norwegian, Russian, and Turkish. It uses the pinned English experiment’s KenLM, dataset revision, predictor implementation, and scoring code.

- Each language downloads and verifies its Wiki40B train, validation, and test shards. The pinned export stores the non-English records as Python bytes representations. The exporter reverses that representation before applying the released preprocessing.
- KenLM fits a word-level modified Kneser–Ney trigram on the complete training split. Evaluation uses the official test split, with article boundaries resetting the context.
- The primary analysis uses up to 25,000 alphabetic test types ranked by training frequency. It evaluates Zipf, Piantadosi, Pimentel, RMS surprisal, and full-variance UID on orthographic character length and on matched estimated phoneme counts.
- Phoneme counts come from the eSpeak-NG voice for each language. A complete-case sensitivity uses exact IPA matches to the 12 English timing values as a common reference and reports the number of covered types for each language.
- The report includes Spearman and Pearson coefficients, weighted MSE and the released root-WMSE, and vocabulary and OOV coverage. The tables also retain paired comparisons, partial correlations, and 10k and punctuation-filter analyses.

Each language writes its own results under **runs/<language>/results**. The supervisor combines completed analyses into **results/REPORT.md**, the cross-language CSVs, and a correlation heatmap. The completion marker is **logs/multilingual.ok**.

[Pimentel et al. (2023)](https://aclanthology.org/2023.emnlp-main.137/) · [Google Wiki40B](https://huggingface.co/datasets/google/wiki40b) · [Released evaluation code](https://github.com/tpimentelms/optimality-of-word-lengths)
