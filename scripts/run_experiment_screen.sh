#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 <config-path> [screen-session-name]" >&2
  exit 1
fi

CONFIG_PATH="$1"
SESSION_NAME="${2:-rethinking_run}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v screen >/dev/null 2>&1; then
  echo "screen is not installed" >&2
  exit 1
fi

if screen -list | grep -q "[.]${SESSION_NAME}[[:space:]]"; then
  echo "screen session already exists: ${SESSION_NAME}" >&2
  exit 1
fi

readarray -t PATH_INFO < <(
  cd "${ROOT_DIR}" && PYTHONPATH=src python - <<'PY' "${CONFIG_PATH}"
from rethinking.config import load_experiment_config
import sys
cfg = load_experiment_config(sys.argv[1])
print(cfg.paths.summary_path)
print(cfg.paths.status_path or "")
PY
)

SUMMARY_PATH="${PATH_INFO[0]}"
STATUS_PATH="${PATH_INFO[1]}"
LOG_PATH="$(dirname "${SUMMARY_PATH}")/$(basename "${SUMMARY_PATH%.*}")_run.log"

mkdir -p "$(dirname "${LOG_PATH}")"

screen -dmS "${SESSION_NAME}" bash -lc \
  "cd '${ROOT_DIR}' && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && PYTHONPATH=src python -m rethinking run-all --config '${CONFIG_PATH}' 2>&1 | tee -a '${LOG_PATH}'"

echo "screen_session=${SESSION_NAME}"
echo "log_path=${LOG_PATH}"
echo "summary_path=${SUMMARY_PATH}"
if [[ -n "${STATUS_PATH}" ]]; then
  echo "status_path=${STATUS_PATH}"
fi
