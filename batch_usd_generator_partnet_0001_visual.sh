#!/bin/bash
#SBATCH --job-name=partnet_usd_0001_visual
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=10G

set -euo pipefail

TARGET_ID="${1:-0001}"

SIF_IMAGE="${SIF_IMAGE:-/cluster/scratch/yangyu1/isaaclab_1.0.sif}"

HOST_CODE_DIR="${HOST_CODE_DIR:-/cluster/home/yangyu1/Isaac/Generate_Grasp}"
HOST_DATA_DIR="${HOST_DATA_DIR:-/cluster/scratch/yangyu1/exports/dataset_partnet}"
HOST_MATERIAL_DIR="${HOST_MATERIAL_DIR:-/cluster/scratch/yangyu1/dataset_obj/material}"
HOST_OUTPUT_DIR="${HOST_OUTPUT_DIR:-${HOST_CODE_DIR}/test/partnet_visual_binding_from_source}"
HOST_CACHE_DIR="${HOST_CACHE_DIR:-/cluster/scratch/yangyu1/.cache_partnet_visual_${SLURM_JOB_ID:-manual_$$}}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_MATERIAL="/material"
CONTAINER_OUTPUT="/output"
CONTAINER_CACHE="/isaac_cache"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/convert_assets_partnet.py"
MATERIAL_CONFIG_IN_CONTAINER="${CONTAINER_CODE}/material_config_partnet.json"

mkdir -p log
mkdir -p "${HOST_OUTPUT_DIR}"
mkdir -p "${HOST_CACHE_DIR}/user" \
         "${HOST_CACHE_DIR}/data" \
         "${HOST_CACHE_DIR}/cache" \
         "${HOST_CACHE_DIR}/logs" \
         "${HOST_CACHE_DIR}/server"

export OMNI_USER_DIR="${CONTAINER_CACHE}/user"
export OMNI_DATA_DIR="${CONTAINER_CACHE}/data"
export OMNI_CACHE_DIR="${CONTAINER_CACHE}/cache"
export OMNI_LOG_DIR="${CONTAINER_CACHE}/logs"
export OMNI_USER_DATA_DIR="${CONTAINER_CACHE}/data"
export OMNI_LOGS_DIR="${CONTAINER_CACHE}/logs"
export OMNI_SERVER_DATA_DIR="${CONTAINER_CACHE}/server"
export EXP_PATH="${CONTAINER_CACHE}"
export PYTHONUNBUFFERED=1

CMD=(
    /isaac-sim/python.sh "${SCRIPT_IN_CONTAINER}"
    --root "${CONTAINER_DATA}"
    --material-root "${CONTAINER_MATERIAL}"
    --material-config "${MATERIAL_CONFIG_IN_CONTAINER}"
    --output "${CONTAINER_OUTPUT}"
    --output-layout grouped
    --rotate-merged-obj
    --force
    --ids "${TARGET_ID}"
)

echo "[Job] $(date) building render-friendly PartNet USD for ${TARGET_ID}"
echo "[Job] Source object dir: ${HOST_DATA_DIR}/${TARGET_ID}"
echo "[Job] Output root: ${HOST_OUTPUT_DIR}"

apptainer exec --nv \
    --home "${HOST_CACHE_DIR}" \
    -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
    -B "${HOST_DATA_DIR}:${CONTAINER_DATA}" \
    -B "${HOST_MATERIAL_DIR}:${CONTAINER_MATERIAL}:ro" \
    -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
    -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
    "${SIF_IMAGE}" \
    "${CMD[@]}"

echo "[Job] Finished at $(date)"
echo "[Job] OBJ: ${HOST_OUTPUT_DIR}/obj/${TARGET_ID}.obj"
echo "[Job] USD: ${HOST_OUTPUT_DIR}/usd/${TARGET_ID}.usd"
