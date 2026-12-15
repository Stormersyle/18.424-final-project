set -euo pipefail
cd /workspace/pimentel-english
while [[ ! -s source_manifest.json ]]; do sleep 4; done
.venv/bin/python -c 'import pyarrow,sentencepiece'
.venv/bin/python -u prepare.py raw --workers 14
touch logs/raw.ok
.venv/bin/python -u prepare.py tokenize --workers 16
touch logs/tokenization.ok