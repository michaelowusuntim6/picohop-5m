#!/usr/bin/env bash
# End-to-end Stage 1 -> Stage 2 -> Export -> C++ inference -> recall eval.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
  PY="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"
else
  PY="${PYTHON:-python3}"
fi
SMOKE=0
for a in "$@"; do [ "$a" = "--smoke-test" ] && SMOKE=1; done

bash "${ROOT_DIR}/scripts/build_cpp.sh"
bash "${ROOT_DIR}/scripts/prepare_corpus.sh"

STEPS=5
TOKENS=8192
SAMPLES=20
if [ "$SMOKE" -eq 0 ]; then
  STEPS=200
  TOKENS=20000000
  SAMPLES=2000
fi

"${PY}" "${ROOT_DIR}/python/train.py" --stage 1 --ctx 2048 --tokens "${TOKENS}" \
  --steps "${STEPS}" --data "${ROOT_DIR}/data/stage1.shard" \
  --out "${ROOT_DIR}/checkpoints/stage1.pt"

"${PY}" "${ROOT_DIR}/python/train.py" --stage 2 --ctx 4096 --samples "${SAMPLES}" \
  --steps "${STEPS}" --data "${ROOT_DIR}/data/stage2.shard" \
  --checkpoint "${ROOT_DIR}/checkpoints/stage1.pt" \
  --out "${ROOT_DIR}/checkpoints/final.pt"

"${PY}" "${ROOT_DIR}/python/export_weights.py" \
  --checkpoint "${ROOT_DIR}/checkpoints/final.pt" --out "${ROOT_DIR}/model.bin"

"${ROOT_DIR}/bin/infer" "${ROOT_DIR}/model.bin" "${ROOT_DIR}/data/vocab.trie" \
  "hello the cat" --tokens 8 --temp 0.8 --top-p 0.9

"${PY}" "${ROOT_DIR}/python/eval_recall.py" \
  --checkpoint "${ROOT_DIR}/checkpoints/final.pt" --samples 2

echo "Pipeline complete (smoke_test=${SMOKE})"
