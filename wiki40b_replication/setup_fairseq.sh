#!/usr/bin/env bash
set -euxo pipefail
cd /workspace/pimentel-english
mkdir -p reference
if [[ ! -d reference/pimentel-training/.git ]]; then
    git clone --depth 1 https://github.com/tpimentelms/fairseq-lm-train-and-eval.git reference/pimentel-training
fi
test "$(git -C reference/pimentel-training rev-parse HEAD)" = d9f4987f9b8f4319595d673b2058b03332e28fc4
git -C reference/pimentel-training -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth 1
src="$PWD/reference/pimentel-training/fairseq"
test "$(git -C "$src" rev-parse HEAD)" = 22a4713a0d4780a79251263bfc92e19001e11aee
if [[ ! -d reference/pimentel-analysis/.git ]]; then
    git clone --depth 1 https://github.com/tpimentelms/optimality-of-word-lengths.git reference/pimentel-analysis
fi
test "$(git -C reference/pimentel-analysis rev-parse HEAD)" = 56a865a00afc16bb160efa555e3f30d6aeae5533
if [[ ! -d reference/wiki-tokenizer/.git ]]; then
    git clone --depth 1 https://github.com/tpimentelms/wiki-tokenizer.git reference/wiki-tokenizer
fi
test "$(git -C reference/wiki-tokenizer rev-parse HEAD)" = 4da445796f84c75e2bc45379adc3a6416de8a630
uv python install 3.10
[[ -x .venv/bin/python ]] || uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.8.0 --torch-backend=cu129
uv pip install --python .venv/bin/python "omegaconf==2.0.6" "hydra-core==1.0.7" "numpy==1.26.4" "cython==0.29.37" setuptools==69.5.1 wheel packaging sentencepiece==0.1.99 sacrebleu bitarray regex tqdm tensorboardX psutil "scikit-learn==1.6.1" "scipy==1.15.3" pandas==2.2.3 pyarrow==19.0.1 cmudict==1.1.1 homoglyphs==2.0.4 g2p-en==2.1.0 nltk==3.9.1
(cd "$src" && /workspace/pimentel-english/.venv/bin/python setup.py build_ext --inplace)
PYTHONPATH="$src" .venv/bin/python -c 'import torch, fairseq; from fairseq.data import data_utils_fast; print(torch.__version__,torch.cuda.get_device_name(),fairseq.__file__)'
.venv/bin/python -m pip freeze > logs/environment.txt || uv pip freeze --python .venv/bin/python > logs/environment.txt
touch logs/fairseq-env.ok
