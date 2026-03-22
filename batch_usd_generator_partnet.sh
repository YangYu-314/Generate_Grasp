#!/bin/bash
#SBATCH --job-name=generate_partnet_usd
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

# ================= Config =================
SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATA_DIR="/cluster/scratch/yangyu1/exports/dataset_partnet"
HOST_MATERIAL_DIR="/cluster/scratch/yangyu1/dataset_obj/material"
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_parallel_partnet/${SLURM_ARRAY_TASK_ID}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_MATERIAL="/material"
CONTAINER_CACHE="/isaac_cache"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/convert_assets_partnet.py"
MATERIAL_CONFIG_IN_CONTAINER="${CONTAINER_CODE}/material_config_partnet.json"

# ================= Discover IDs =================
mapfile -t ALL_IDS < <(
    find "${HOST_DATA_DIR}" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort
)

TOTAL_ITEMS=${#ALL_IDS[@]}
if [ "${TOTAL_ITEMS}" -eq 0 ]; then
    echo "No object directories found under ${HOST_DATA_DIR}."
    exit 1
fi

NUM_TASKS=$((SLURM_ARRAY_TASK_MAX - SLURM_ARRAY_TASK_MIN + 1))
CHUNK_SIZE=$(( (TOTAL_ITEMS + NUM_TASKS - 1) / NUM_TASKS ))

MY_START=$(( SLURM_ARRAY_TASK_ID * CHUNK_SIZE ))
MY_END=$(( MY_START + CHUNK_SIZE ))

if [ "${MY_START}" -ge "${TOTAL_ITEMS}" ]; then
    echo "Task ID ${SLURM_ARRAY_TASK_ID} has no work. Exiting."
    exit 0
fi

TASK_IDS=( "${ALL_IDS[@]:MY_START:CHUNK_SIZE}" )

echo "Job Array ID: ${SLURM_ARRAY_TASK_ID}"
echo "Total objects: ${TOTAL_ITEMS}"
echo "Chunk size: ${CHUNK_SIZE}"
echo "Processing indices: ${MY_START} to $(( MY_END - 1 ))"
echo "First ID: ${TASK_IDS[0]}"
echo "Last ID: ${TASK_IDS[$(( ${#TASK_IDS[@]} - 1 ))]}"
echo "Cache dir: ${HOST_CACHE_DIR}"

# ================= MKDIR =================
mkdir -p "${HOST_CACHE_DIR}"
mkdir -p log
mkdir -p "${HOST_CACHE_DIR}/user" \
         "${HOST_CACHE_DIR}/data" \
         "${HOST_CACHE_DIR}/cache" \
         "${HOST_CACHE_DIR}/logs" \
         "${HOST_CACHE_DIR}/server"

# ================= ENV =================
export OMNI_USER_DIR="${CONTAINER_CACHE}/user"
export OMNI_DATA_DIR="${CONTAINER_CACHE}/data"
export OMNI_CACHE_DIR="${CONTAINER_CACHE}/cache"
export OMNI_LOG_DIR="${CONTAINER_CACHE}/logs"

export OMNI_USER_DATA_DIR="${CONTAINER_CACHE}/data"
export OMNI_LOGS_DIR="${CONTAINER_CACHE}/logs"
export OMNI_SERVER_DATA_DIR="${CONTAINER_CACHE}/server"
export EXP_PATH="${CONTAINER_CACHE}"
export PYTHONUNBUFFERED=1

# ================= RUN =================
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
    -B "${HOST_MATERIAL_DIR}:${CONTAINER_MATERIAL}" \
    -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
    "${SIF_IMAGE}" \
    "${CMD[@]}"

echo "Sub-job finished at $(date)"
