#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-rethinking}"

PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-pypi.org files.pythonhosted.org}"

conda run -n "${ENV_NAME}" env \
  PIP_INDEX_URL="${PIP_INDEX_URL}" \
  PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST}" \
  python -m pip install \
  numpy \
  torch \
  transformers \
  sentencepiece
