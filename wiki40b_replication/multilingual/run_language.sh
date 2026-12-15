#!/usr/bin/env bash
set -euo pipefail
cd /workspace/pimentel-english/multilingual
export PYTHONPATH=/workspace/pimentel-english
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lang="$1"
root="$PWD/runs/$lang"
py=../.venv/bin/python
ken=../reference/kenlm/build/bin
mkdir -p "$root"/{results,ngram/tmp}
exec 9>"$root/pipeline.lock"
flock -x 9
if [[ -f "$root/complete" ]]; then exit 0; fi

if [[ ! -s "$root/raw_stats.json" ]]; then
    "$py" -u prepare_language.py "$lang"
fi
if [[ ! -s "$root/ngram/model.binary" ]]; then
    if [[ ! -s "$root/ngram/model.arpa" ]]; then
        "$ken/lmplz" -o 3 -S 20G -T "$root/ngram/tmp" --discount_fallback --skip_symbols \
            --text "$root/raw/train.txt" --arpa "$root/ngram/model.arpa.part"
        mv "$root/ngram/model.arpa.part" "$root/ngram/model.arpa"
    fi
    "$ken/build_binary" trie "$root/ngram/model.arpa" "$root/ngram/model.binary.part"
    mv "$root/ngram/model.binary.part" "$root/ngram/model.binary"
fi
if [[ ! -s "$root/results/ngram_test.json" ]]; then
    "$py" -u ../score_words.py ngram --model "$root/ngram/model.binary" \
        --raw "$root/raw/test.txt" --output "$root/results/ngram_test.parquet"
fi
if [[ ! -s "$root/results/word_frequencies.parquet" ]]; then
    "$py" -u prepare_language.py "$lang" --frequencies
fi
while [[ ! -f "$PWD/logs/analysis-code.ok" ]]; do sleep 10; done
"$py" -u analyze_language.py "$lang"
touch "$root/complete"
