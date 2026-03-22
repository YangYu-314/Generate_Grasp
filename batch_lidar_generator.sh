#!/bin/bash
#SBATCH --job-name=gen_lidar_fibonacci
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0-77
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=20G

# Batch script for LiDAR generation - processes multiple objects in parallel
# Uses SLURM job arrays to distribute work across multiple GPUs
# Each task processes a chunk of object IDs sequentially within the same GPU

set -euo pipefail

# ================= Config =================
SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATA_DIR="/cluster/scratch/yangyu1/dataset_obj/rotate"
HOST_ASSETS_DIR="/cluster/scratch/yangyu1/isaacsim_assets"
HOST_OUTPUT_DIR="/cluster/scratch/yangyu1/lidar_output_fibonacci"

HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_batch_lidar/${SLURM_ARRAY_TASK_ID}"
HOST_KIT_CACHE_DIR="${HOST_CACHE_DIR}/kit-cache"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_CACHE="/isaac_cache"
CONTAINER_ASSETS="/isaacsim_assets"
CONTAINER_OUTPUT="/output"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/Generator/usd_dataset.py"
INPUT_ROOT_IN_CONTAINER="${CONTAINER_DATA}"

ASSETS_ROOT_PATH="${CONTAINER_ASSETS}/Assets/Isaac/5.1"

# ================= CHUNK CALCULATION =================
TOTAL_Start=0
TOTAL_END=3040
TOTAL_ITEMS=$((TOTAL_END - TOTAL_Start + 1))

NUM_TASKS=$((SLURM_ARRAY_TASK_MAX - SLURM_ARRAY_TASK_MIN + 1))
CHUNK_SIZE=$(( (TOTAL_ITEMS + NUM_TASKS - 1) / NUM_TASKS ))

MY_START=$(( TOTAL_Start + SLURM_ARRAY_TASK_ID * CHUNK_SIZE ))
MY_END=$(( MY_START + CHUNK_SIZE - 1 ))

if [ $MY_END -gt $TOTAL_END ]; then
    MY_END=$TOTAL_END
fi

if [ $MY_START -gt $TOTAL_END ]; then
    echo "Task ID $SLURM_ARRAY_TASK_ID has no work. Exiting."
    exit 0
fi

ID_LIST=$(seq -s ' ' $MY_START $MY_END)

echo "Job Array ID: ${SLURM_ARRAY_TASK_ID}"
echo "Processing range: ${MY_START} to ${MY_END}"
echo "Output Directory: ${HOST_OUTPUT_DIR}"

# ================= PREPARE DIRECTORIES =================
mkdir -p "${HOST_CACHE_DIR}"
mkdir -p "${HOST_KIT_CACHE_DIR}"
mkdir -p "${HOST_OUTPUT_DIR}"
mkdir -p log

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
# Batch process LiDAR data by iterating through object IDs.
# Each ID is processed in a separate Isaac Sim instance to ensure complete cleanup
# and avoid CUDA/memory issues from long-running processes.

for CURRENT_ID in $ID_LIST; do
    echo "----------------------------------------------------------------"
    echo "Starting Process for Object ID: ${CURRENT_ID} at $(date)"

    # Error handling: if one ID fails, continue with the next one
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
        --root "${INPUT_ROOT_IN_CONTAINER}" \
        --output-dir "${CONTAINER_OUTPUT}" \
        --ids "${CURRENT_ID}" \
        --include-bottom \
        --frames 50 \
        --warmup 10 \
        --cameras 8 \
        --camera-distance 0.8 \
        --camera-warmup 3 \
        --camera-max-depth 2.0 \
        --visualize || echo "[WARNING] Failed to process ID: ${CURRENT_ID}"

done

echo "Job ${SLURM_ARRAY_TASK_ID} finished at $(date)"
