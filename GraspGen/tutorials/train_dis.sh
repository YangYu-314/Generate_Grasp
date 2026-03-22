#!/usr/bin/env bash
#SBATCH --job-name=graspgen_train_dis
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=5
#SBATCH --mem-per-cpu=8G
#SBATCH --time=96:00:00

set -euo pipefail

# Usage examples:
#   sbatch train_dis.sh                                      # use base lidar_config_xyz.yaml only
#   sbatch train_dis.sh scripts/lidar_discriminator_xyz.yaml
#   sbatch train_dis.sh scripts/lidar_discriminator_intensity.yaml --generator-ckpt /path/to/gen_last.pth --seed 41
#
# Arguments:
#   [positional] EXTRA_CFG : optional extra YAML (will be loaded via GRASPGEN_EXTRA_CONFIG)
#   --generator-ckpt PATH  : pretrained generator checkpoint for ptv3 encoder
#   --seed SEED            : override data.random_seed for reproducibility

EXTRA_CFG=""
GENERATOR_CKPT=""
SEED=""
CFG_NAME=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --generator-ckpt)
      if [[ $# -lt 2 ]]; then
        echo "Error: --generator-ckpt requires a path argument" >&2
        exit 1
      fi
      GENERATOR_CKPT="$2"
      shift 2
      ;;
    --seed)
      if [[ $# -lt 2 ]]; then
        echo "Error: --seed requires an integer argument" >&2
        exit 1
      fi
      SEED="$2"
      shift 2
      ;;
    --*)
      echo "Error: unknown argument: $1" >&2
      exit 1
      ;;
    *)
      # First positional argument is treated as extra config YAML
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
  CFG_BASENAME="$(basename "${EXTRA_CFG}")"
  CFG_NAME="${CFG_BASENAME%.yaml}"
  CFG_NAME="${CFG_NAME%.yml}"
fi

if [[ -n "${GENERATOR_CKPT}" ]]; then
  if command -v readlink >/dev/null 2>&1; then
    GEN_CKPT_ABS="$(readlink -f "${GENERATOR_CKPT}")"
  else
    GEN_CKPT_ABS="$(cd "$(dirname "${GENERATOR_CKPT}")" && pwd)/$(basename "${GENERATOR_CKPT}")"
  fi
  echo "Using generator checkpoint as object encoder: ${GEN_CKPT_ABS}"
  EXTRA_ARGS+=("discriminator.checkpoint_object_encoder_pretrained=${GEN_CKPT_ABS}")
fi

if [[ -n "${SEED}" ]]; then
  echo "Using random seed: ${SEED}"
  EXTRA_ARGS+=("data.random_seed=${SEED}")
fi

# Code directory (absolute path, since Slurm copies this script)
CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp/GraspGen"

# Basic training hyperparameters (similar to generator, but smaller batch)
NEPOCH=5000
BATCH=8
NWORKER=4
PRINT_FREQ=100
SAVE_FREQ=500
EVAL_FREQ=100

# Log directory on cluster scratch
LOG_ROOT="/cluster/scratch/yangyu1/output/graspgen_train_dis"
mkdir -p "${LOG_ROOT}"
RUN_TAG="${CFG_NAME:-${SLURM_JOB_NAME:-graspgen_dis}}"
LOG_DIR="${LOG_ROOT}/${RUN_TAG}_${SLURM_JOB_ID:-manual}"
mkdir -p "$LOG_DIR"

echo "Running Discriminator Training job in ${LOG_DIR}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
  echo "SLURM job detected: ${SLURM_JOB_ID}"
fi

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
    train.model_name='discriminator' \
    eval.model_name='discriminator' \
    "${EXTRA_ARGS[@]}"
