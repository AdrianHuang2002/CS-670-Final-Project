#!/usr/bin/env bash
# Set up the external code, Conda environments and model files.
#
#   environment/setup.sh repos     clone GVHMR, WHAM and GMR at the tested commits
#   environment/setup.sh eval      environment for data, evaluation and tests (CPU)
#   environment/setup.sh gmr       environment for retargeting (CPU)
#   environment/setup.sh gvhmr     environment for GVHMR
#   environment/setup.sh wham      environment for WHAM; compiles CUDA code for DPVO
#   environment/setup.sh weights   download model weights (about 6 GB) and link the body models
#   environment/setup.sh check     verify all model files by checksum
#
# Run the steps in this order. On a cluster, use a compute node with internet access for the
# environments, and one with a GPU for "wham". Read the README first for the licensed files.
set -euo pipefail

PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HERE=$PROJECT/environment
GMR_DIR=${GMR_DIR:-$PROJECT/../GMR}
SMPL_DIR=${SMPL_DIR:-$PROJECT/assets/body_models/smpl}
SMPLX_DIR=${SMPLX_DIR:-$GMR_DIR/assets/body_models/smplx}
export PYTHONNOUSERSITE=1 MAX_JOBS=${SLURM_CPUS_PER_TASK:-4}

usage() { sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"; }

load_modules() { # Needed only on clusters that provide the "module" command.
  set +u
  type module &>/dev/null || { [[ ! -f /etc/profile ]] || source /etc/profile; }
  if type module &>/dev/null; then module purge; module load "$@"; fi
  set -u
}

find_conda() {
  if [[ -n ${CONDA_ROOT:-} ]]; then echo "$CONDA_ROOT"
  elif [[ -d $PROJECT/../miniconda3 ]]; then echo "$PROJECT/../miniconda3"
  else conda info --base; fi
}

new_environment() { # new_environment NAME PYTHON [PACKAGE ...]
  local name=$1 version=$2 base
  shift 2
  base=$(find_conda)
  set +u
  source "$base/etc/profile.d/conda.sh"
  if [[ -d $base/envs/$name ]]; then
    echo "The Conda environment '$name' already exists. Remove it first, or skip this step." >&2
    exit 1
  fi
  conda create -y -n "$name" -c conda-forge "python=$version" pip "$@"
  conda activate "$name"
  set -u
}

clone() { # clone URL COMMIT FOLDER
  [[ -e $3 ]] || { git clone "$1" "$3" && git -C "$3" checkout --detach "$2"; }
  [[ $(git -C "$3" rev-parse HEAD) == "$2" ]] || { echo "$3 is not at commit $2" >&2; exit 1; }
  echo "Ready: $3"
}

repos() {
  clone https://github.com/zju3dv/GVHMR.git ee960bb6e2ea2d381aa97f08e9b71ef320b624b1 "$PROJECT/GVHMR"
  clone https://github.com/yohanshin/WHAM.git 2b54f7797391c94876848b905ed875b154c4a295 "$PROJECT/WHAM"
  git -C "$PROJECT/WHAM" submodule update --init --recursive
  clone https://github.com/YanjieZe/GMR.git fc171c87e6cdf4a9dd2ecb98279d3c400d881eee "$GMR_DIR"
}

evaluation() {
  new_environment "${EVAL_ENV:-cs670_eval}" 3.10 ffmpeg
  python -m pip install -r "$HERE/cs670_eval/requirements.txt"
}

gmr() {
  new_environment "${GMR_ENV:-gmr}" 3.10
  python -m pip install -r "$HERE/gmr/requirements.txt"
  python -m pip install --no-deps -e "$GMR_DIR"
}

gvhmr() {
  load_modules gcc/9.4.0 cuda/12.1 ffmpeg/7.0.2
  new_environment "${GVHMR_ENV:-gvhmr}" 3.10
  python -m pip install pip==24.0 wheel setuptools==75.8.0
  python -m pip install -c "$HERE/gvhmr/constraints.txt" -r "$PROJECT/GVHMR/requirements.txt"
  python -m pip install --no-build-isolation -e "$PROJECT/GVHMR"
}

wham() {
  local dpvo=$PROJECT/WHAM/third-party/DPVO
  load_modules gcc/9.4.0 cuda/11.8 ffmpeg/7.0.2
  new_environment "${WHAM_ENV:-wham}" 3.9
  python -m pip install pip==24.0 wheel==0.45.1 setuptools==59.5.0 ninja
  python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 \
    --extra-index-url https://download.pytorch.org/whl/cu113
  python -m pip install -c "$HERE/wham/constraints.txt" --no-build-isolation -r "$PROJECT/WHAM/requirements.txt"
  python -m pip install -c "$HERE/wham/constraints.txt" --no-build-isolation -e "$PROJECT/WHAM/third-party/ViTPose"
  python -m pip install torch-scatter==2.0.9 --no-index -f https://data.pyg.org/whl/torch-1.11.0+cu113.html
  python -m pip install fvcore iopath
  python -m pip install pytorch3d==0.7.2 --no-index \
    -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu113_pyt1110/download.html
  if [[ ! -d $dpvo/thirdparty/eigen-3.4.0 ]]; then
    curl -L --fail https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip -o "$dpvo/eigen.zip"
    unzip -q "$dpvo/eigen.zip" -d "$dpvo/thirdparty"
    rm "$dpvo/eigen.zip"
  fi
  # DPVO supplies WHAM's camera motion. Its CUDA code must support the GPU that runs it:
  # 7.0 is V100, 8.6 is A16, A40 and RTX 30. Other GPUs may need another value.
  CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")} \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-7.0;8.6+PTX} \
    python -m pip install --no-build-isolation "$dpvo"
}

link() { # link SOURCE TARGET: keep an existing target
  [[ -e $1 ]] || { echo "Missing: $1" >&2; exit 1; }
  mkdir -p "$(dirname "$2")"
  [[ -e $2 ]] || ln -s "$(realpath "$1")" "$2"
}

download() { # download URL TARGET: resumes an interrupted download
  [[ ! -e $2 ]] || return 0
  mkdir -p "$(dirname "$2")"
  curl -L --fail --retry 3 -C - "$1" -o "$2.partial"
  mv "$2.partial" "$2"
}

drive() { # drive FILE_ID TARGET: uses the gdown installed for WHAM
  [[ ! -e $2 ]] || return 0
  mkdir -p "$(dirname "$2")"
  "$(find_conda)/envs/${WHAM_ENV:-wham}/bin/gdown" "https://drive.google.com/uc?id=$1&export=download&confirm=t" -O "$2.partial"
  mv "$2.partial" "$2"
}

weights() {
  local gvhmr=$PROJECT/GVHMR/inputs/checkpoints wham=$PROJECT/WHAM file letter name
  # Mirror used by the official GVHMR demo, at a fixed revision.
  local mirror=https://huggingface.co/camenduru/GVHMR/resolve/21b32d5389e2e59c0737d4c4095bbc0b8c23f66b
  for file in gvhmr/gvhmr_siga24_release.ckpt hmr2/epoch=10-step=25000.ckpt vitpose/vitpose-h-multi-coco.pth yolo/yolov8x.pt; do
    download "$mirror/$file" "$gvhmr/$file"
  done
  # WHAM uses three of the same files.
  link "$gvhmr/hmr2/epoch=10-step=25000.ckpt" "$wham/checkpoints/hmr2a.ckpt"
  link "$gvhmr/vitpose/vitpose-h-multi-coco.pth" "$wham/checkpoints/vitpose-h-multi-coco.pth"
  link "$gvhmr/yolo/yolov8x.pt" "$wham/checkpoints/yolov8x.pt"
  # File IDs from WHAM's fetch_demo_data.sh.
  drive 19qkI-a6xuwob9_RFNSPWf1yWErwVVlks "$wham/checkpoints/wham_vit_bedlam_w_3dpw.pth.tar"
  drive 1kXTV4EYb-BI3H7J-bkR3Bc4gT9zfnHGT "$wham/checkpoints/dpvo.pth"
  if [[ ! -e $wham/dataset/body_models/J_regressor_wham.npy ]]; then
    drive 1pbmzRbWGgae6noDIyQOnohzaVnX_csUZ "$wham/dataset/body_models.tar.gz"
    tar -xzf "$wham/dataset/body_models.tar.gz" -C "$wham/dataset"
  fi
  # Licensed body models: you must download these yourself (see the README).
  for name in neutral:neutral female:f male:m; do
    letter=${name#*:} name=${name%:*}
    file=$(find "$SMPL_DIR" -name "basicmodel_${letter}_lbs_10_207_0_v1.1.0.pkl" | head -1)
    link "${file:-$SMPL_DIR/basicmodel_${letter}_lbs_10_207_0_v1.1.0.pkl}" "$gvhmr/body_models/smpl/SMPL_${name^^}.pkl"
    link "$file" "$wham/dataset/body_models/smpl/SMPL_${name^^}.pkl"
  done
  link "$SMPLX_DIR" "$gvhmr/body_models/smplx"
}

check() { (cd "$PROJECT" && sha256sum -c "$HERE/assets.sha256"); }

case ${1:-help} in
  eval) evaluation ;;
  repos | gmr | gvhmr | wham | weights | check) "$1" ;;
  help | -h | --help) usage ;;
  *) usage >&2; exit 2 ;;
esac
