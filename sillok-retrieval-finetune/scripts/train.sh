#!/usr/bin/env bash
# Convenience wrapper: activate the virtual environment and start a run.
#
#   bash scripts/train.sh configs/qwen3-4b.yaml
#   bash scripts/train.sh configs/qwen3-4b.yaml "lr=3e-5,epochs=1.0"
#
# A long run should be detached so that losing the terminal does not kill it:
#   nohup bash scripts/train.sh configs/qwen3-8b.yaml > train.log 2>&1 &
# If it does die, rerunning the same command resumes from the last checkpoint.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

CONFIG="${1:?usage: bash scripts/train.sh <config.yaml> [override_csv]}"
OVERRIDE="${2:-}"
[ -f "${CONFIG}" ] || { echo "config not found: ${CONFIG}" >&2; exit 1; }

if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
PYTHON="${PYTHON:-$(command -v python || command -v python3)}"

# -u keeps stdout unbuffered, so a redirected log fills in as the run goes
ARGS=(-u -m sillok_ft.train --config "${CONFIG}")
[ -n "${OVERRIDE}" ] && ARGS+=(--override "${OVERRIDE}")
echo "[train] ${PYTHON} ${ARGS[*]}"
exec "${PYTHON}" "${ARGS[@]}"
