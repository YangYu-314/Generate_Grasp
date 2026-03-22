#!/bin/bash
set -euo pipefail

SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_CONVERTED_DIR="/cluster/scratch/yangyu1/dataset_obj/converted"
HOST_ASSETS_DIR="/cluster/scratch/yangyu1/isaacsim_assets"
HOST_OUTPUT_DIR="${HOST_CODE_DIR}/test_git_legacy"

TEST_ID="1"
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_test_lidar_git_legacy_${TEST_ID}"
HOST_KIT_CACHE_DIR="${HOST_CACHE_DIR}/kit-cache"

CONTAINER_CODE="/code"
CONTAINER_CACHE="/isaac_cache"
CONTAINER_ASSETS="/isaacsim_assets"
CONTAINER_OUTPUT="/output"
CONTAINER_CONVERTED="/converted"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/Generator/usd_dataset_git_legacy.py"
ASSETS_ROOT_PATH="${CONTAINER_ASSETS}/Assets/Isaac/5.1"
HOST_USD_FILE="${HOST_CONVERTED_DIR}/usd/${TEST_ID}.usd"
USD_IN_CONTAINER="${CONTAINER_CONVERTED}/${TEST_ID}.usd"
OBJECT_OUTPUT_DIR="${HOST_OUTPUT_DIR}/${TEST_ID}"

mkdir -p "${HOST_CACHE_DIR}" "${HOST_KIT_CACHE_DIR}" "${HOST_OUTPUT_DIR}"

if [ ! -f "${HOST_USD_FILE}" ]; then
    echo "[ERROR] USD not found: ${HOST_USD_FILE}"
    exit 1
fi

export OMNI_FORCE_HEADLESS="1"
export OMNI_CODE_RUNNER_NO_GUI="1"
export DISPLAY=""
export OMNI_USER_DATA_DIR="${CONTAINER_CACHE}/data"
export OMNI_CACHE_DIR="${CONTAINER_CACHE}/cache"
export OMNI_LOGS_DIR="${CONTAINER_CACHE}/logs"
export OMNI_SERVER_DATA_DIR="${CONTAINER_CACHE}/server"
export EXP_PATH="${CONTAINER_CACHE}"
export OMNI_ASSETS_ROOT="${CONTAINER_CODE}/assets_root"


echo "[Info] Using legacy git script: ${SCRIPT_IN_CONTAINER}"
echo "[Info] Using USD file: ${HOST_USD_FILE}"
echo "[Info] LiDAR count: 12"
echo "[Info] LiDAR distance: 0.6"

apptainer exec --nv \
    --home "${HOST_CACHE_DIR}" \
    --env ISAAC_ASSETS_PATH="${ASSETS_ROOT_PATH}" \
    --env PYTHONUNBUFFERED=1 \
    -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
    -B "${HOST_CONVERTED_DIR}/usd:${CONTAINER_CONVERTED}" \
    -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
    -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
    -B "${HOST_ASSETS_DIR}:${CONTAINER_ASSETS}:ro" \
    -B "${HOST_KIT_CACHE_DIR}:/isaac-sim/kit/cache" \
    "${SIF_IMAGE}" \
    /isaac-sim/python.sh -u "${SCRIPT_IN_CONTAINER}" \
    --usd "${USD_IN_CONTAINER}" \
    --output-dir "${CONTAINER_OUTPUT}" \
    --include-bottom \
    --frames 50 \
    --warmup 10 \
    --lidar-distance 0.6 \
    --lidars 12 \
    --visualize

echo "[Done] Legacy git raw outputs written to: ${OBJECT_OUTPUT_DIR}"
echo "  - ${OBJECT_OUTPUT_DIR}/${TEST_ID}.npy"
echo "  - ${OBJECT_OUTPUT_DIR}/${TEST_ID}_viz_intensity.png"
