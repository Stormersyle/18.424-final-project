#!/usr/bin/env bash
set -euo pipefail
cd /workspace/pimentel-english
while [[ ! -f logs/kenlm-build.ok || ! -f logs/raw.ok ]]; do sleep 10; done
mkdir -p ngram/tmp
ken=reference/kenlm/build/bin
if [[ ! -s ngram/english-3gram.binary ]]; then
    if [[ ! -s ngram/english-3gram.arpa ]]; then
        "$ken/lmplz" -o 3 -S 48G -T "$PWD/ngram/tmp" --discount_fallback --skip_symbols \
            --text raw/train.txt --arpa ngram/english-3gram.arpa.part
        mv ngram/english-3gram.arpa.part ngram/english-3gram.arpa
    fi
    "$ken/build_binary" trie ngram/english-3gram.arpa ngram/english-3gram.binary.part
    mv ngram/english-3gram.binary.part ngram/english-3gram.binary
fi
touch logs/ngram-model.ok
