#!/usr/bin/env bash
# Creates an isolated CPU-friendly environment for EMDB parsing, SMPL FK,
# evaluation metrics, statistics, and video preprocessing.
# Does NOT modify your existing gmr, env_isaaclab, or genesis environments.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
ENV_NAME="${ENV_NAME:-cs670_eval}"
REQUIREMENTS_FILE="${SCRIPT_DIR}/requirements-core.txt"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda is not on PATH. Activate your Miniconda installation first." >&2
  exit 1
fi
if [[ ! -f "${REQUIREMENTS_FILE}" ]]; then
  echo "ERROR: requirements-core.txt must be alongside this script." >&2
  exit 1
fi
if [[ ! -d "${PROJECT_ROOT}" ]]; then
  echo "ERROR: project root does not exist: ${PROJECT_ROOT}" >&2
  exit 1
fi

echo "Project: ${PROJECT_ROOT}"
echo "Environment: ${ENV_NAME}"

eval "$(conda shell.bash hook)"
if conda env list --json | python -c 'import json,sys,os; n=sys.argv[1]; d=json.load(sys.stdin); sys.exit(0 if any(os.path.basename(p.rstrip("/"))==n for p in d["envs"]) else 1)' "${ENV_NAME}"; then
  echo "Conda environment already exists; reusing ${ENV_NAME}."
else
  # ffmpeg is useful for making RGB-only MP4s from EMDB image folders.
  conda create -y -n "${ENV_NAME}" -c conda-forge python=3.10 pip ffmpeg
fi
conda activate "${ENV_NAME}"
python -m pip install --upgrade pip setuptools wheel

# CPU torch is sufficient for GT SMPL forward kinematics and downstream metrics.
# Model inference happens in independent GPU environments.
python -m pip install 'torch==2.3.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r "${REQUIREMENTS_FILE}"
python -m pip check

mkdir -p \
  "${PROJECT_ROOT}/data/manifests" \
  "${PROJECT_ROOT}/data/processed" \
  "${PROJECT_ROOT}/outputs/gvhmr" \
  "${PROJECT_ROOT}/outputs/wham" \
  "${PROJECT_ROOT}/outputs/gmr" \
  "${PROJECT_ROOT}/outputs/metrics" \
  "${PROJECT_ROOT}/results/figures" \
  "${PROJECT_ROOT}/third_party"

python - <<'PY'
import sys
import numpy, scipy, pandas, cv2, torch, smplx, sklearn, imageio
print("\nEnvironment check")
print("  Python:", sys.version.split()[0])
print("  NumPy:", numpy.__version__)
print("  PyTorch:", torch.__version__)
print("  OpenCV:", cv2.__version__)
print("  SMPL-X import: OK")
print("  CUDA enabled in eval env:", torch.cuda.is_available())
print("\nEvaluation environment is ready.")
PY

printf '\nNext commands:\n  conda activate %s\n  python cs670_setup/check_b0_environment.py --env eval\n  python cs670_setup/emdb_inventory.py --root ../EMDB --selected-only\n' "${ENV_NAME}"
