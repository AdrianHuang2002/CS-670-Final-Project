#!/bin/bash
#SBATCH --job-name=cs670-gt
#SBATCH --partition=cpu
#SBATCH --array=0-17
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/gt-%A_%a.out
#SBATCH --error=results/logs/gt-%A_%a.err

set -euo pipefail
cd /scratch4/workspace/junyunhuang_umass_edu-adrian_tmp/CS-670_FinalProject
: "${CS670_SMPL_MODEL_DIR:?Set CS670_SMPL_MODEL_DIR to the licensed SMPL model directory}"
sequence="$(../miniconda3/envs/cs670_eval/bin/python -c 'import sys,yaml; item=yaml.safe_load(open("configs/gt_sequences.yaml"))["sequences"][int(sys.argv[1])]; print(item if isinstance(item,str) else item["id"])' "${SLURM_ARRAY_TASK_ID}")"
# The manifest has one frame-cropped dictionary entry for P1_12.
if [[ "${SLURM_ARRAY_TASK_ID}" == "6" ]]; then
    ../miniconda3/envs/cs670_eval/bin/python scripts/run_gt_baseline.py \
      --stage all --manifest configs/gt_p1_12.yaml \
      --smpl-model-dir "${CS670_SMPL_MODEL_DIR}"
else
    ../miniconda3/envs/cs670_eval/bin/python scripts/run_gt_baseline.py \
      --stage all --sequence "${sequence}" \
      --smpl-model-dir "${CS670_SMPL_MODEL_DIR}"
fi
