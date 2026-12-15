#!/usr/bin/env bash
set -euxo pipefail
cd /workspace/pimentel-english
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev libbz2-dev liblzma-dev zlib1g-dev
if [[ ! -d reference/kenlm/.git ]]; then
    git clone --depth 1 https://github.com/kpu/kenlm.git reference/kenlm
fi
git -C reference/kenlm rev-parse HEAD > logs/kenlm-commit.txt
cmake -S reference/kenlm -B reference/kenlm/build -DCMAKE_BUILD_TYPE=Release -DKENLM_MAX_ORDER=6
cmake --build reference/kenlm/build -j 12 --target lmplz build_binary
touch logs/kenlm-build.ok
