#!/bin/bash
#SBATCH --job-name=gen_lidar_old_test_1
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=20G

set -euo pipefail

# ================= Config =================
SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATA_DIR="/cluster/scratch/yangyu1/dataset_obj/rotate"
HOST_ASSETS_DIR="/cluster/scratch/yangyu1/isaacsim_assets"
HOST_OUTPUT_DIR="${HOST_CODE_DIR}/test_true_old_pair_batch"

TEST_ID="1"
HOST_USD_FILE="${HOST_DATA_DIR}/usd/${TEST_ID}.usd"

HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_batch_lidar_old_test_1/${SLURM_JOB_ID}"
HOST_KIT_CACHE_DIR="${HOST_CACHE_DIR}/kit-cache"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_CACHE="/isaac_cache"
CONTAINER_ASSETS="/isaacsim_assets"
CONTAINER_OUTPUT="/output"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/Generator/usd_dataset_old.py"
USD_IN_CONTAINER="${CONTAINER_DATA}/usd/${TEST_ID}.usd"
ASSETS_ROOT_PATH="${CONTAINER_ASSETS}/Assets/Isaac/5.1"

OBJECT_OUTPUT_DIR="${HOST_OUTPUT_DIR}/${TEST_ID}"

echo "[Job] $(date) starting old+old LiDAR test for ${TEST_ID}"
echo "[Job] Running on host: $(hostname)"
echo "[Job] Using script: ${SCRIPT_IN_CONTAINER}"
echo "[Job] Using USD: ${HOST_USD_FILE}"
echo "[Job] Output dir: ${OBJECT_OUTPUT_DIR}"

# ================= PREPARE DIRECTORIES =================
mkdir -p "${HOST_CACHE_DIR}"
mkdir -p "${HOST_KIT_CACHE_DIR}"
mkdir -p "${HOST_OUTPUT_DIR}"
mkdir -p log

if [ ! -f "${HOST_USD_FILE}" ]; then
    echo "[ERROR] USD not found: ${HOST_USD_FILE}"
    exit 1
fi

# ================= ENV VARIABLES =================
export OMNI_FORCE_HEADLESS="1"
export OMNI_CODE_RUNNER_NO_GUI="1"
export DISPLAY=""
export OMNI_USER_DATA_DIR="${CONTAINER_CACHE}/data"
export OMNI_CACHE_DIR="${CONTAINER_CACHE}/cache"
export OMNI_LOGS_DIR="${CONTAINER_CACHE}/logs"
export OMNI_SERVER_DATA_DIR="${CONTAINER_CACHE}/server"
export EXP_PATH="${CONTAINER_CACHE}"
export OMNI_ASSETS_ROOT="${CONTAINER_CODE}/assets_root"

# ================= RUN =================
apptainer exec --nv \
    --home "${HOST_CACHE_DIR}" \
    --env ISAAC_ASSETS_PATH="${ASSETS_ROOT_PATH}" \
    -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
    -B "${HOST_DATA_DIR}:${CONTAINER_DATA}" \
    -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
    -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
    -B "${HOST_ASSETS_DIR}:${CONTAINER_ASSETS}:ro" \
    -B "${HOST_KIT_CACHE_DIR}:/isaac-sim/kit/cache" \
    "${SIF_IMAGE}" \
    /isaac-sim/python.sh "${SCRIPT_IN_CONTAINER}" \
    --usd "${USD_IN_CONTAINER}" \
    --output-dir "${CONTAINER_OUTPUT}" \
    --include-bottom \
    --lidars 6 \
    --frames 50 \
    --warmup 10 \
    --visualize \
    --save-debug-stage || echo "[WARNING] Failed to process ID: ${TEST_ID}"
