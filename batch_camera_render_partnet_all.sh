#!/bin/bash
#SBATCH --job-name=partnet_camera_all
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0-59
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=20G

set -euo pipefail

# Batch render the current approved PartNet RGB recipe:
# - dataset_partnet USDs
# - camera-only rendering
# - elevated upper-hemisphere camera sampling
# - 0.5 m camera distance
# - wood ground plane enabled
# - softened lighting rig from Generator/usd_dataset.py
#
# Usage:
#   sbatch batch_camera_render_partnet_all.sh
#   sbatch batch_camera_render_partnet_all.sh 0001
#   sbatch batch_camera_render_partnet_all.sh 0001 0002 0003

HOST_CODE_DIR="${HOST_CODE_DIR:-/cluster/home/yangyu1/Isaac/Generate_Grasp}"
HOST_PARTNET_DIR="${HOST_PARTNET_DIR:-/cluster/scratch/yangyu1/exports/dataset_partnet}"
HOST_OUTPUT_ROOT="${HOST_OUTPUT_ROOT:-/cluster/scratch/yangyu1/partnet_camera_render_softlight_v1}"
RENDER_SCRIPT="${HOST_CODE_DIR}/batch_camera_render_local.sh"

mkdir -p log
mkdir -p "${HOST_OUTPUT_ROOT}"

if [[ ! -x "${RENDER_SCRIPT}" ]]; then
    echo "[ERROR] Render wrapper is not executable: ${RENDER_SCRIPT}"
    exit 1
fi

if [ "$#" -gt 0 ]; then
    ALL_IDS=("$@")
else
    mapfile -t ALL_IDS < <(
        find "${HOST_PARTNET_DIR}" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort
    )
fi

FILTERED_IDS=()
for obj_id in "${ALL_IDS[@]}"; do
    if [[ -f "${HOST_PARTNET_DIR}/${obj_id}/${obj_id}.usd" ]]; then
        FILTERED_IDS+=("${obj_id}")
    else
        echo "[Warning] Missing USD for ${obj_id}, skipping."
    fi
done

TOTAL_ITEMS=${#FILTERED_IDS[@]}
if [ "${TOTAL_ITEMS}" -eq 0 ]; then
    echo "[ERROR] No valid dataset_partnet USDs found."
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
    echo "Task ID ${TASK_ID} has no assigned objects. Exiting."
    exit 0
fi

TASK_IDS=("${FILTERED_IDS[@]:MY_START:CHUNK_SIZE}")

echo "[Batch] Array task: ${TASK_ID}"
echo "[Batch] Total objects: ${TOTAL_ITEMS}"
echo "[Batch] Chunk size: ${CHUNK_SIZE}"
echo "[Batch] Output root: ${HOST_OUTPUT_ROOT}"
echo "[Batch] Rendering IDs: ${TASK_IDS[*]}"

SUCCESS_COUNT=0
FAIL_COUNT=0
FAILED_IDS=()

for obj_id in "${TASK_IDS[@]}"; do
    usd_path="${HOST_PARTNET_DIR}/${obj_id}/${obj_id}.usd"
    echo
    echo "[Batch] ===== Rendering ${obj_id} ====="
    if env \
        HOST_OUTPUT_DIR="${HOST_OUTPUT_ROOT}" \
        CAMERAS=8 \
        CAMERA_DISTANCE=0.5 \
        CAMERA_WARMUP=3 \
        CAMERA_READY_TIMEOUT=90 \
        CAMERA_MAX_DEPTH=2.0 \
        GROUND_PLANE=1 \
        WARMUP=10 \
        bash "${RENDER_SCRIPT}" "${usd_path}"; then
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    else
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_IDS+=("${obj_id}")
        echo "[Batch][Warning] Render failed for ${obj_id}; continuing."
    fi
done

echo
echo "[Batch] Finished task ${TASK_ID}"
echo "[Batch] Successful renders: ${SUCCESS_COUNT}"
echo "[Batch] Failed renders: ${FAIL_COUNT}"

if [ "${FAIL_COUNT}" -gt 0 ]; then
    echo "[Batch] Failed IDs: ${FAILED_IDS[*]}"
    exit 1
fi
