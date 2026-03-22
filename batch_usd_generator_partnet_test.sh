#!/bin/bash
#SBATCH --job-name=generate_partnet_usd_test
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --time=02:00:00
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
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_parallel_partnet_test/${SLURM_JOB_ID}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_MATERIAL="/material"
CONTAINER_CACHE="/isaac_cache"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/convert_assets_partnet.py"
MATERIAL_CONFIG_IN_CONTAINER="${CONTAINER_CODE}/material_config_partnet.json"

# Default smoke coverage set:
# 0018: aluminum, rubber, steel
# 1840: clear_glass, steel, wood
# 1611: ceramic_glass, dirt, leaf_grass, stone
# 4636: fabric, leather, plastic, steel
# 0574: brass, rubber, steel
# 3279: ceramic_glass, water, wood
DEFAULT_TEST_IDS="0018 1840 1611 4636 0574 3279"
TEST_IDS="${TEST_IDS:-$DEFAULT_TEST_IDS}"
START_INDEX="${START_INDEX:-0}"
VISUAL_MODE="${VISUAL_MODE:-default}"
read -r -a SELECTED_IDS <<< "${TEST_IDS}"
LIMIT="${LIMIT:-${#SELECTED_IDS[@]}}"

if [ "${#SELECTED_IDS[@]}" -eq 0 ]; then
    echo "No test IDs configured."
    exit 1
fi

if [ "${START_INDEX}" -ge "${#SELECTED_IDS[@]}" ]; then
    echo "START_INDEX=${START_INDEX} is out of range for ${#SELECTED_IDS[@]} selected IDs."
    exit 1
fi

TASK_IDS=( "${SELECTED_IDS[@]:START_INDEX:LIMIT}" )
if [ "${#TASK_IDS[@]}" -eq 0 ]; then
    echo "No IDs selected with TEST_IDS='${TEST_IDS}', START_INDEX=${START_INDEX}, LIMIT=${LIMIT}."
    exit 1
fi

echo "Smoke test objects: ${TASK_IDS[*]}"
echo "Default coverage IDs: ${DEFAULT_TEST_IDS}"
echo "Force regenerate: enabled"
echo "Cache dir: ${HOST_CACHE_DIR}"

for oid in "${TASK_IDS[@]}"; do
    if [ ! -d "${HOST_DATA_DIR}/${oid}" ]; then
        echo "Missing object directory: ${HOST_DATA_DIR}/${oid}"
        exit 1
    fi
done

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
    apptainer exec --nv
    --home "${HOST_CACHE_DIR}"
    -B "${HOST_CODE_DIR}:${CONTAINER_CODE}"
    -B "${HOST_DATA_DIR}:${CONTAINER_DATA}"
    -B "${HOST_MATERIAL_DIR}:${CONTAINER_MATERIAL}"
    -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}"
    "${SIF_IMAGE}"
    /isaac-sim/python.sh "${SCRIPT_IN_CONTAINER}"
    --root "${CONTAINER_DATA}"
    --material-root "${CONTAINER_MATERIAL}"
    --material-config "${MATERIAL_CONFIG_IN_CONTAINER}"
    --output-layout source
    --visual-mode "${VISUAL_MODE}"
    --rotate-merged-obj
    --force
    --ids "${TASK_IDS[@]}"
)

"${CMD[@]}"

echo "Smoke test finished at $(date)"
