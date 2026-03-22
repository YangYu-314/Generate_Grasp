#!/bin/bash
#SBATCH --job-name=gen_lidar_missing
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0-19
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=20G

# Batch script for regenerating 97 missing LiDAR data samples
# Distributes missing IDs evenly across 20 tasks (~5 IDs per task)

set -euo pipefail

# ================= Config =================
SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATA_DIR="/cluster/scratch/yangyu1/dataset_obj/rotate"
HOST_ASSETS_DIR="/cluster/scratch/yangyu1/isaacsim_assets"
HOST_OUTPUT_DIR="/cluster/scratch/yangyu1/lidar_output_fibonacci"

HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_batch_lidar_missing/${SLURM_ARRAY_TASK_ID}"
HOST_KIT_CACHE_DIR="${HOST_CACHE_DIR}/kit-cache"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_CACHE="/isaac_cache"
CONTAINER_ASSETS="/isaacsim_assets"
CONTAINER_OUTPUT="/output"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/Generator/usd_dataset.py"
INPUT_ROOT_IN_CONTAINER="${CONTAINER_DATA}"

ASSETS_ROOT_PATH="${CONTAINER_ASSETS}/Assets/Isaac/5.1"

# ================= MISSING IDs DISTRIBUTION =================
# 97 missing IDs distributed evenly across 20 tasks
declare -a MISSING_ID_LISTS=(
    "156 234 819 873 874"           # Task 0 (5 ids)
    "875 876 877 878 879"           # Task 1 (5 ids)
    "880 881 882 883 884"           # Task 2 (5 ids)
    "885 886 887 888 889"           # Task 3 (5 ids)
    "890 891 892 893 894"           # Task 4 (5 ids)
    "895 896 1170 1554 1693"        # Task 5 (5 ids)
    "1694 1695 1696 1697 1698"      # Task 6 (5 ids)
    "1699 1700 1701 1702 1703"      # Task 7 (5 ids)
    "1704 1705 1706 1707 1708"      # Task 8 (5 ids)
    "1709 1710 1711 1712 1713"      # Task 9 (5 ids)
    "1714 1715 1716 1991 2691"      # Task 10 (5 ids)
    "2723 2724 2725 2726 2727"      # Task 11 (5 ids)
    "2728 2729 2925 2969 2970"      # Task 12 (5 ids)
    "2971 2972 2973 2974 2975"      # Task 13 (5 ids)
    "2976 2977 2978 2979 2980"      # Task 14 (5 ids)
    "2981 2982 2983 2984 2985"      # Task 15 (5 ids)
    "2986 2987 2988 2989 2990"      # Task 16 (5 ids)
    "2991 2992 2993 2994 2995"      # Task 17 (5 ids)
    "2996 2997 2998 2999 3000"      # Task 18 (5 ids)
    "3001 3002"                     # Task 19 (2 ids)
)

# Get IDs for this task
ID_LIST=${MISSING_ID_LISTS[$SLURM_ARRAY_TASK_ID]}

echo "Task ${SLURM_ARRAY_TASK_ID}: Processing IDs: ${ID_LIST}"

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
for CURRENT_ID in $ID_LIST; do
    echo "================================================================"
    echo "Task ${SLURM_ARRAY_TASK_ID}: Processing ID ${CURRENT_ID} at $(date)"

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
        --visualize || echo "[WARNING] Failed to process ID: ${CURRENT_ID}"
done

echo "Job ${SLURM_ARRAY_TASK_ID} finished at $(date)"
