#!/usr/bin/env bash
# Run the pipeline: EMDB video -> GVHMR / WHAM -> GMR -> Unitree G1 -> metrics.
#
#   ./run.sh all [SEQUENCE ...]        every stage in order
#   ./run.sh STAGE [SEQUENCE ...]      one stage
#
# Stages, in order:
#   prepare    ground-truth human motion and RGB clips from EMDB
#   infer      GVHMR and WHAM (needs an NVIDIA GPU)
#   adapt      convert both outputs to one joint format
#   retarget   GMR to the Unitree G1 for B0, GVHMR and WHAM
#   evaluate   metrics, averages and CSV tables
# Also: test (unit tests, no data needed).
#
# Without sequences, all clips in configs/sequences.txt are used. Finished outputs are
# skipped, so an interrupted run can simply be started again. OVERWRITE=1 repeats them.
set -euo pipefail

PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$PROJECT"

usage() { sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"; }

find_conda() {
  if [[ -n ${CONDA_ROOT:-} ]]; then echo "$CONDA_ROOT"
  elif [[ -d $PROJECT/../miniconda3 ]]; then echo "$PROJECT/../miniconda3"
  else conda info --base; fi
}

# in_env ENVIRONMENT "MODULES" COMMAND...: run in a Conda environment, in a subshell.
in_env() (
  local environment=$1 modules=$2
  shift 2
  set +u # Cluster profile and Conda scripts read unset variables.
  if [[ -n $modules ]]; then
    type module &>/dev/null || { [[ ! -f /etc/profile ]] || source /etc/profile; }
    if type module &>/dev/null; then
      module purge
      module load $modules || exit 1
    fi
  fi
  source "$CONDA/etc/profile.d/conda.sh"
  conda activate "$environment" || exit 1
  set -u
  # MuJoCo is used for kinematics only, so it needs no display or graphics library.
  export PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT/src" MUJOCO_GL=disable
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
  # The models must use the installed weights and never download or update anything.
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$CONDA_PREFIX/var/ultralytics"
  exec "$@"
)

stage() { # stage ENVIRONMENT "MODULES" ARGUMENTS...
  local environment=$1 modules=$2
  shift 2
  in_env "$environment" "$modules" python -m motion_eval "$@" "${options[@]}" || status=1
}

prepare() {
  stage "$EVAL_ENV" "" ground-truth
  stage "$EVAL_ENV" "" video
}
infer() {
  if ! nvidia-smi -L &>/dev/null; then
    echo "The infer stage needs an NVIDIA GPU. On a cluster, run it inside a GPU job." >&2
    return 1
  fi
  stage "$GVHMR_ENV" "$GVHMR_MODULES" infer --method gvhmr
  stage "$WHAM_ENV" "$WHAM_MODULES" infer --method wham
}
adapt() {
  stage "$EVAL_ENV" "" adapt --method gvhmr
  stage "$EVAL_ENV" "" adapt --method wham
}
retarget() {
  local method
  for method in b0 gvhmr wham; do stage "$GMR_ENV" "" retarget --method "$method"; done
}
evaluate() {
  stage "$EVAL_ENV" "" evaluate
  in_env "$EVAL_ENV" "" python -m motion_eval summary "${selection[@]}" || status=1
}

EVAL_ENV=${EVAL_ENV:-cs670_eval} GMR_ENV=${GMR_ENV:-gmr} GVHMR_ENV=${GVHMR_ENV:-gvhmr} WHAM_ENV=${WHAM_ENV:-wham}
# Compiler, CUDA and FFmpeg modules, used only where the "module" command exists.
GVHMR_MODULES=${GVHMR_MODULES-gcc/9.4.0 cuda/12.1 ffmpeg/7.0.2}
WHAM_MODULES=${WHAM_MODULES-gcc/9.4.0 cuda/11.8 ffmpeg/7.0.2}

command=${1:-help}
[[ $# -eq 0 ]] || shift
selection=()
[[ $# -eq 0 ]] || selection=(--sequence "$@")
options=("${selection[@]}")
[[ ${OVERWRITE:-0} != 1 ]] || options+=(--overwrite)
status=0

case $command in
  help | -h | --help) usage; exit ;;
  all | prepare | infer | adapt | retarget | evaluate | test) CONDA=$(find_conda) ;;
  *) usage >&2; exit 2 ;;
esac
case $command in
  all) prepare; infer; adapt; retarget; evaluate ;;
  test) in_env "$EVAL_ENV" "" python -m pytest -q -p no:cacheprovider "$PROJECT"/tests/test_motion_*.py || status=1 ;;
  *) "$command" ;;
esac
[[ $status -eq 0 ]] || echo "Some work failed; see the messages above. Start the same command again to retry only that part." >&2
exit "$status"
