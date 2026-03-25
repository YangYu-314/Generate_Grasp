#!/bin/bash
#SBATCH --job-name=partnet_usd_inplace_visual
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0-59
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=10G

set -euo pipefail

# Rebuild PartNet merged OBJ/USD assets in place under:
#   /cluster/scratch/yangyu1/exports/dataset_partnet/<id>/<id>.{obj,usd}
#
# Usage:
#   sbatch batch_usd_generator_partnet_inplace_visual.sh
#   sbatch batch_usd_generator_partnet_inplace_visual.sh 0001
#   sbatch batch_usd_generator_partnet_inplace_visual.sh 0001 0002 0003

SIF_IMAGE="${SIF_IMAGE:-/cluster/scratch/yangyu1/isaaclab_1.0.sif}"

HOST_CODE_DIR="${HOST_CODE_DIR:-/cluster/home/yangyu1/Isaac/Generate_Grasp}"
HOST_DATA_DIR="${HOST_DATA_DIR:-/cluster/scratch/yangyu1/exports/dataset_partnet}"
HOST_MATERIAL_DIR="${HOST_MATERIAL_DIR:-/cluster/scratch/yangyu1/dataset_obj/material}"
HOST_CACHE_DIR="${HOST_CACHE_DIR:-/cluster/scratch/yangyu1/.cache_parallel_partnet_inplace/${SLURM_ARRAY_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_MATERIAL="/material"
CONTAINER_CACHE="/isaac_cache"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/convert_assets_partnet.py"
MATERIAL_CONFIG_IN_CONTAINER="${CONTAINER_CODE}/material_config_partnet.json"

mkdir -p log
mkdir -p "${HOST_CACHE_DIR}"
mkdir -p "${HOST_CACHE_DIR}/user" \
         "${HOST_CACHE_DIR}/data" \
         "${HOST_CACHE_DIR}/cache" \
         "${HOST_CACHE_DIR}/logs" \
         "${HOST_CACHE_DIR}/server"

if [ "$#" -gt 0 ]; then
    ALL_IDS=("$@")
else
    mapfile -t ALL_IDS < <(
        find "${HOST_DATA_DIR}" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort
    )
fi

TOTAL_ITEMS=${#ALL_IDS[@]}
if [ "${TOTAL_ITEMS}" -eq 0 ]; then
    echo "No object directories found under ${HOST_DATA_DIR}."
    exit 1
fi

ARRAY_MIN="${SLURM_ARRAY_TASK_MIN:-0}"
ARRAY_MAX="${SLURM_ARRAY_TASK_MAX:-0}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
NUM_TASKS=$((ARRAY_MAX - ARRAY_MIN + 1))
CHUNK_SIZE=$(((TOTAL_ITEMS + NUM_TASKS - 1) / NUM_TASKS))
MY_INDEX=$((TASK_ID - ARRAY_MIN))
MY_START=$((MY_INDEX * CHUNK_SIZE))

if [ "${MY_START}" -ge "${TOTAL_ITEMS}" ]; then
    echo "Task ID ${TASK_ID} has no work. Exiting."
    exit 0
fi

TASK_IDS=("${ALL_IDS[@]:MY_START:CHUNK_SIZE}")

echo "Job Array ID: ${TASK_ID}"
echo "Total objects: ${TOTAL_ITEMS}"
echo "Chunk size: ${CHUNK_SIZE}"
echo "Processing IDs: ${TASK_IDS[*]}"
echo "Cache dir: ${HOST_CACHE_DIR}"
echo "Data dir: ${HOST_DATA_DIR}"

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
    --output-layout source
    --rotate-merged-obj
    --force
    --ids "${TASK_IDS[@]}"
)

apptainer exec --nv \
    --home "${HOST_CACHE_DIR}" \
    -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
    -B "${HOST_DATA_DIR}:${CONTAINER_DATA}" \
    -B "${HOST_MATERIAL_DIR}:${CONTAINER_MATERIAL}:ro" \
    -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
    "${SIF_IMAGE}" \
    "${CMD[@]}"

echo "Sub-job finished at $(date)"
