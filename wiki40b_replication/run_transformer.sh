#!/usr/bin/env bash
set -euo pipefail
cd /workspace/pimentel-english
export PYTHONPATH="$PWD/reference/pimentel-training/fairseq"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
py=.venv/bin/python
stage=${1:-full}
flags=(
    --task language_modeling --arch transformer_lm --share-decoder-input-output-embed
    --dropout 0.1 --optimizer adam --adam-betas '(0.9, 0.98)' --weight-decay 0.01 --clip-norm 0.0
    --lr 0.0005 --lr-scheduler inverse_sqrt --warmup-updates 4000 --warmup-init-lr 1e-07
    --tokens-per-sample 512 --sample-break-mode none --max-tokens 32768 --update-freq 1
    --fp16 --max-epoch 100 --patience 3 --seed 7 --keep-last-epochs 1 --log-format json
)
if [[ "$stage" == smoke || "$stage" == benchmark ]]; then
    workspace="smoke"
    updates=2
    recovery_interval=0
    if [[ "$stage" == benchmark ]]; then
        workspace="smoke/throughput"
        updates=30
        recovery_interval=10
    fi
    mkdir -p "$workspace"
    "$py" - "$workspace" "$stage" <<'PY'
import random
from pathlib import Path
import sys
rng = random.Random(7)
vocabulary = [f"▁term{i:05}" for i in range(32000)]
root = Path(sys.argv[1])
train_size = 2048 if sys.argv[2] == "benchmark" else 130
(root / "dict.txt").write_text("".join(f"{word} 10\n" for word in vocabulary), encoding="utf-8")
for split, n in [("train", train_size), ("validation", 24), ("test", 24)]:
    text = "".join(" ".join(rng.choices(vocabulary, k=511)) + "\n" for i in range(n))
    (root / f"{split}.txt").write_text(text, encoding="utf-8")
PY
    "$py" -m fairseq_cli.preprocess --only-source --srcdict "$workspace/dict.txt" \
        --trainpref "$workspace/train.txt" --validpref "$workspace/validation.txt" --testpref "$workspace/test.txt" \
        --destdir "$workspace/binary" --workers 2
    PIMENTEL_RECOVERY_INTERVAL="$recovery_interval" "$py" train_wrapper.py "$workspace/binary" "${flags[@]}" \
        --save-dir "$workspace/checkpoints" --max-update "$updates" --log-interval 1 \
        --num-workers 0 --required-batch-size-multiple 1
    touch "logs/transformer-$stage.ok"
elif [[ "$stage" == full ]]; then
    while [[ ! -f logs/tokenization.ok || ! -f logs/transformer-smoke.ok ]]; do sleep 15; done
    if [[ ! -f logs/fairseq-preprocess.ok ]]; then
        "$py" -m fairseq_cli.preprocess --only-source \
            --trainpref unigram/train.txt --validpref unigram/validation.txt --testpref unigram/test.txt \
            --destdir binary --workers 20
        touch logs/fairseq-preprocess.ok
    fi
    PIMENTEL_RECOVERY_INTERVAL=1000 "$py" train_wrapper.py binary "${flags[@]}" \
        --save-dir checkpoints --max-update 100000 --log-interval 100
    test -s checkpoints/checkpoint_best.pt
    touch logs/training.ok
else
    printf 'Unrecognized training stage %s\n' "$stage" >&2
    exit 2
fi
