#!/usr/bin/env bash
set -euo pipefail
cd /workspace/pimentel-english
mkdir -p nltk_data/{taggers,corpora}
for spec in taggers/averaged_perceptron_tagger_eng taggers/averaged_perceptron_tagger corpora/cmudict; do
    filename="${spec##*/}"
    directory="nltk_data/${spec%/*}"
    curl -fLSs --retry 3 --connect-timeout 8 --max-time 60 "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/$spec.zip?download=true" -o "$directory/$filename.zip.part"
    mv "$directory/$filename.zip.part" "$directory/$filename.zip"
    .venv/bin/python -m zipfile -e "$directory/$filename.zip" "$directory"
done
NLTK_DATA="$PWD/nltk_data" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -c 'from g2p_en import G2p; print(G2p()("quasihaprion"))'
touch logs/nltk.ok
