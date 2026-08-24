#!/usr/bin/env bash
# Bootstrap a fresh GPU box: virtual environment, PyTorch, dependencies,
# and optionally FlashAttention-2.
#
#   bash scripts/setup.sh                 # full install
#   SKIP_FA2=1 bash scripts/setup.sh      # skip FlashAttention-2, use sdpa
#   CUDA_INDEX=cu121 bash scripts/setup.sh
#   USE_SYSTEM_SITE=1 bash scripts/setup.sh  # let .venv see the machine's packages,
#                                            # so a preinstalled CUDA torch is reused
#   PYBIN=/usr/bin/python3.12 bash scripts/setup.sh   # build .venv on this interpreter
#
# Assumes a machine that already has an NVIDIA driver. Installing PyTorch into a
# fresh environment downloads a few GB.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

CUDA_INDEX="${CUDA_INDEX:-cu124}"
say() { printf '\033[0;32m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[0;33m[setup]\033[0m %s\n' "$*"; }

say "repository: ${REPO_ROOT}"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
  warn "nvidia-smi not found; training will fall back to CPU and will be very slow"
fi

say "step 1/4 - virtual environment"
# --system-site-packages exposes only the packages of the very interpreter the
# environment is built on, so reusing the machine's torch means building on the
# interpreter that carries it, which is not always the newest one installed.
has_cuda_torch() {
  "$1" -c "import torch, sys; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if v >= (2, 3) and torch.version.cuda else 1)" 2>/dev/null
}
PYBIN="${PYBIN:-}"
if [ -z "${PYBIN}" ] && [ "${USE_SYSTEM_SITE:-0}" = "1" ] && [ ! -d .venv ]; then
  for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
    found="$(command -v "${candidate}" || true)"
    if [ -n "${found}" ] && has_cuda_torch "${found}"; then
      say "  ${found} already carries a CUDA torch; building .venv on it"
      PYBIN="${found}"
      break
    fi
  done
  [ -n "${PYBIN}" ] || warn "  no interpreter has a CUDA torch; one will be downloaded"
fi
PYBIN="${PYBIN:-$(command -v python3.11 || command -v python3.10 || command -v python3)}"
say "  interpreter: ${PYBIN} ($(${PYBIN} -V 2>&1))"
if [ -d .venv ]; then
  say "  reusing .venv (delete it to rebuild; USE_SYSTEM_SITE only applies when .venv is created)"
elif [ "${USE_SYSTEM_SITE:-0}" = "1" ]; then
  # The environment sees the machine's packages but installs its own on top,
  # so the pins in requirements.txt still win; a torch that is already there
  # is found by the check in step 2 instead of being downloaded again.
  say "  creating .venv with --system-site-packages"
  "${PYBIN}" -m venv --system-site-packages .venv
else
  "${PYBIN}" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip wheel setuptools >/dev/null

say "step 2/4 - PyTorch"
if python -c "import torch, sys; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if v >= (2, 3) and torch.version.cuda else 1)" 2>/dev/null; then
  python -c "import torch; print('  found torch', torch.__version__, 'cuda', torch.version.cuda)"
else
  warn "  no suitable CUDA build of torch; installing from the ${CUDA_INDEX} index"
  pip install --index-url "https://download.pytorch.org/whl/${CUDA_INDEX}" torch
fi

say "step 3/4 - requirements.txt"
pip install -r requirements.txt

say "step 4/4 - FlashAttention-2 (optional)"
if [ "${SKIP_FA2:-0}" = "1" ]; then
  warn "  skipped by request; set attn_impl: sdpa in your config"
elif python -c "import flash_attn" 2>/dev/null; then
  say "  already installed"
else
  # The wheel must match the installed torch ABI, so this runs after torch.
  # pip can succeed with a wheel built against another torch; only an import
  # shows whether the install works, so check it here rather than at the first
  # training step.
  if pip install flash-attn --no-build-isolation; then
    python -c "import flash_attn" 2>/dev/null || \
      warn "  flash-attn installed but does not import (wheel built against another torch?); the trainer will fall back to sdpa"
  else
    warn "  FlashAttention-2 install failed; the trainer will fall back to sdpa"
  fi
fi

python -c "import torch; print('[setup] torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"
say "done. Next: python -m sillok_ft.train --config configs/smoke.yaml"
