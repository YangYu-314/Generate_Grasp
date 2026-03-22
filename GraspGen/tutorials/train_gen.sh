#!/usr/bin/env bash
#SBATCH --job-name=graspgen_train
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=5
#SBATCH --mem-per-cpu=8G
#SBATCH --time=96:00:00

set -euo pipefail

# Usage examples:
#   sbatch train.sh
#   sbatch train.sh scripts/lidar_config_xyz.yaml
#   sbatch train.sh scripts/lidar_config_xyz.yaml --seed 41

EXTRA_CFG=""
SEED=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed)
      [[ $# -ge 2 ]] || { echo "Error: --seed requires an integer argument" >&2; exit 1; }
      SEED="$2"
      shift 2
      ;;
    --*)
      echo "Error: unknown argument: $1" >&2
      exit 1
      ;;
    *)
      if [[ -z "${EXTRA_CFG}" ]]; then
        EXTRA_CFG="$1"
        shift
      else
        echo "Error: only a single extra config argument is supported, extra: $1" >&2
        exit 1
      fi
      ;;
  esac
done

EXTRA_ARGS=()

if [[ -n "${EXTRA_CFG}" ]]; then
  if command -v readlink >/dev/null 2>&1; then
    EXTRA_CFG_ABS="$(readlink -f "${EXTRA_CFG}")"
  else
    EXTRA_CFG_ABS="$(cd "$(dirname "${EXTRA_CFG}")" && pwd)/$(basename "${EXTRA_CFG}")"
  fi
  export GRASPGEN_EXTRA_CONFIG="${EXTRA_CFG_ABS}"
  echo "Using extra config: ${GRASPGEN_EXTRA_CONFIG}"
fi

if [[ -n "${SEED}" ]]; then
  echo "Using random seed: ${SEED}"
  EXTRA_ARGS+=("data.random_seed=${SEED}")
fi

# Code directory (absolute path, since Slurm copies this script)
CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp/GraspGen"

# Basic training hyperparameters
NEPOCH=5000
BATCH=12
NWORKER=4
PRINT_FREQ=100
SAVE_FREQ=500
EVAL_FREQ=100
# NGPU=4

# Log directory on cluster scratch
LOG_ROOT="/cluster/scratch/yangyu1/output/graspgen_train"
mkdir -p "$LOG_ROOT"
LOG_DIR="${LOG_ROOT}/${SLURM_JOB_NAME:-graspgen}_${SLURM_JOB_ID:-manual}"
mkdir -p "$LOG_DIR"

echo "Running Training job in ${LOG_DIR}"
[[ -n "${SLURM_JOB_ID:-}" ]] && echo "SLURM job detected: ${SLURM_JOB_ID}"

source /cluster/home/yangyu1/grasp/bin/activate
cd "${CODE_DIR}/scripts"

python train_graspgen.py \
  train.log_dir="${LOG_DIR}" \
  train.batch_size="${BATCH}" \
  train.num_epochs="${NEPOCH}" \
  train.num_workers="${NWORKER}" \
  train.print_freq="${PRINT_FREQ}" \
  train.save_freq="${SAVE_FREQ}" \
  train.eval_freq="${EVAL_FREQ}" \
  "${EXTRA_ARGS[@]}"
