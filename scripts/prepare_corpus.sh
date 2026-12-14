#!/usr/bin/env bash
# Build vocab.trie and pre-tokenize the synthetic corpora into .shard files.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
  PY="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"
else
  PY="${PYTHON:-python3}"
fi
mkdir -p "${ROOT_DIR}/data"

"${PY}" "${ROOT_DIR}/python/gen_multihop_data.py" --wordlist "${ROOT_DIR}/data/words.txt" --out ""
"${ROOT_DIR}/bin/prep_data" build-trie "${ROOT_DIR}/data/words.txt" "${ROOT_DIR}/data/vocab.trie"

"${PY}" "${ROOT_DIR}/python/gen_multihop_data.py" --kind short --ctx 1024 \
  --samples 64 --out "${ROOT_DIR}/data/stage1.shard"
"${PY}" "${ROOT_DIR}/python/gen_multihop_data.py" --kind 2hop --ctx 4096 \
  --samples 20 --out "${ROOT_DIR}/data/stage2.shard"
"${PY}" "${ROOT_DIR}/python/gen_multihop_data.py" --kind 3hop --ctx 4096 \
  --samples 10 --out "${ROOT_DIR}/data/multihop.shard"
"${PY}" "${ROOT_DIR}/python/gen_multihop_data.py" --kind vartrack --ctx 4096 \
  --samples 10 --out "${ROOT_DIR}/data/vartrack.shard"

echo "Corpus prepared in ${ROOT_DIR}/data"
