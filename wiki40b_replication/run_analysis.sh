#!/usr/bin/env bash
set -euo pipefail
cd /workspace/pimentel-english
export PYTHONPATH="$PWD/reference/pimentel-training/fairseq"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export NLTK_DATA="$PWD/nltk_data"
py=.venv/bin/python
stage=${1:-final}
mkdir -p results

if [[ "$stage" == frequencies ]]; then
    while [[ ! -f logs/tokenization.ok ]]; do sleep 15; done
    "$py" -u frequencies.py
    touch logs/frequencies.ok
elif [[ "$stage" == ngram ]]; then
    while [[ ! -f logs/ngram-model.ok ]]; do sleep 15; done
    "$py" -u score_words.py ngram --model ngram/english-3gram.binary \
        --raw raw/test.txt --output results/ngram_test.parquet
    touch logs/ngram-score.ok
elif [[ "$stage" == final ]]; then
    while [[ ! -f logs/training.ok ]]; do sleep 30; done
    "$py" -u score_words.py fairseq binary --task language_modeling --path checkpoints/checkpoint_best.pt \
        --fp16 --batch-size 32 --tokens-per-sample 512 --context-window 256 --post-process unigramlm \
        --sample-break-mode none --num-workers 0 --results-path results/transformer_test.parquet
    touch logs/transformer-score.ok
    while [[ ! -f logs/ngram-score.ok || ! -f logs/frequencies.ok ]]; do sleep 30; done
    "$py" -u analyze_replication.py
    touch logs/replication.ok
else
    printf 'Unrecognized analysis stage %s\n' "$stage" >&2
    exit 2
fi
