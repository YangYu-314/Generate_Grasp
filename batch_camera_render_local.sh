#!/bin/bash
#SBATCH --job-name=camera_render_local
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=20G

set -euo pipefail

# Single-object local camera/depth rendering entrypoint.
# Usage:
#   sbatch batch_camera_render_local.sh [OBJECT_ID_OR_USD_PATH]
#   bash batch_camera_render_local.sh [OBJECT_ID_OR_USD_PATH]
#
# Examples:
#   bash batch_camera_render_local.sh 0001
#   bash batch_camera_render_local.sh /cluster/home/yangyu1/Isaac/Generate_Grasp/test/material_diag_with_nonvisual/usd/0001.usd
#   USD_SOURCE_MODE=dataset_partnet bash batch_camera_render_local.sh 0001

TARGET_INPUT="${1:-0001}"

# ================= Config =================
SIF_IMAGE="${SIF_IMAGE:-/cluster/scratch/yangyu1/isaaclab_1.0.sif}"

HOST_CODE_DIR="${HOST_CODE_DIR:-/cluster/home/yangyu1/Isaac/Generate_Grasp}"
HOST_TEST_ROOT="${HOST_TEST_ROOT:-${HOST_CODE_DIR}/test}"
HOST_PARTNET_DIR="${HOST_PARTNET_DIR:-/cluster/scratch/yangyu1/exports/dataset_partnet}"
HOST_MATERIAL_DIR="${HOST_MATERIAL_DIR:-/cluster/scratch/yangyu1/dataset_obj/material}"
HOST_ASSETS_DIR="${HOST_ASSETS_DIR:-/cluster/scratch/yangyu1/isaacsim_assets/}"
HOST_OUTPUT_DIR="${HOST_OUTPUT_DIR:-${HOST_CODE_DIR}/test/camera_render_local}"

USD_SOURCE_MODE="${USD_SOURCE_MODE:-test_with_nonvisual}"

CAMERAS="${CAMERAS:-8}"
CAMERA_DISTANCE="${CAMERA_DISTANCE:-0.5}"
CAMERA_WARMUP="${CAMERA_WARMUP:-3}"
CAMERA_READY_TIMEOUT="${CAMERA_READY_TIMEOUT:-60}"
CAMERA_MAX_DEPTH="${CAMERA_MAX_DEPTH:-2.0}"
GROUND_PLANE="${GROUND_PLANE:-0}"
SAVE_DEBUG_STAGE="${SAVE_DEBUG_STAGE:-0}"
WARMUP="${WARMUP:-10}"

RUN_TAG="${SLURM_JOB_ID:-manual_$$}"
HOST_CACHE_DIR="${HOST_CACHE_DIR:-/cluster/scratch/yangyu1/.cache_camera_render_local/${RUN_TAG}}"
HOST_KIT_CACHE_DIR="${HOST_KIT_CACHE_DIR:-${HOST_CACHE_DIR}/kit-cache}"

CONTAINER_CODE="/code"
CONTAINER_PARTNET="/data"
CONTAINER_MATERIAL="/material"
CONTAINER_CACHE="/isaac_cache"
CONTAINER_ASSETS="/isaacsim_assets"
CONTAINER_OUTPUT="/output"
CONTAINER_TEST_ROOT="/test_root"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/Generator/usd_dataset.py"
ASSETS_ROOT_PATH="${CONTAINER_ASSETS}/Assets/Isaac/5.1"
GROUND_ARGS=()
if [[ "${GROUND_PLANE}" == "1" ]]; then
    GROUND_ARGS+=(--ground-plane)
fi
DEBUG_ARGS=()
if [[ "${SAVE_DEBUG_STAGE}" == "1" ]]; then
    DEBUG_ARGS+=(--save-debug-stage)
fi

if [[ "${TARGET_INPUT}" == *.usd ]]; then
    HOST_USD_FILE="${TARGET_INPUT}"
    if [[ "${HOST_USD_FILE}" == "${HOST_TEST_ROOT}/"* ]]; then
        USD_IN_CONTAINER="${CONTAINER_TEST_ROOT}/${HOST_USD_FILE#${HOST_TEST_ROOT}/}"
    elif [[ "${HOST_USD_FILE}" == "${HOST_PARTNET_DIR}/"* ]]; then
        USD_IN_CONTAINER="${CONTAINER_PARTNET}/${HOST_USD_FILE#${HOST_PARTNET_DIR}/}"
    else
        echo "[ERROR] USD path must live under HOST_TEST_ROOT or HOST_PARTNET_DIR for this wrapper:"
        echo "        HOST_TEST_ROOT=${HOST_TEST_ROOT}"
        echo "        HOST_PARTNET_DIR=${HOST_PARTNET_DIR}"
        echo "        HOST_USD_FILE=${HOST_USD_FILE}"
        exit 1
    fi
else
    case "${USD_SOURCE_MODE}" in
        test_with_nonvisual)
            HOST_USD_FILE="${HOST_TEST_ROOT}/material_diag_with_nonvisual/usd/${TARGET_INPUT}.usd"
            USD_IN_CONTAINER="${CONTAINER_TEST_ROOT}/material_diag_with_nonvisual/usd/${TARGET_INPUT}.usd"
            ;;
        test_no_nonvisual)
            HOST_USD_FILE="${HOST_TEST_ROOT}/material_diag_no_nonvisual/usd/${TARGET_INPUT}.usd"
            USD_IN_CONTAINER="${CONTAINER_TEST_ROOT}/material_diag_no_nonvisual/usd/${TARGET_INPUT}.usd"
            ;;
        dataset_partnet)
            if [[ -f "${HOST_PARTNET_DIR}/${TARGET_INPUT}/${TARGET_INPUT}.usd" ]]; then
                HOST_USD_FILE="${HOST_PARTNET_DIR}/${TARGET_INPUT}/${TARGET_INPUT}.usd"
                USD_IN_CONTAINER="${CONTAINER_PARTNET}/${TARGET_INPUT}/${TARGET_INPUT}.usd"
            elif [[ -f "${HOST_PARTNET_DIR}/usd/${TARGET_INPUT}.usd" ]]; then
                HOST_USD_FILE="${HOST_PARTNET_DIR}/usd/${TARGET_INPUT}.usd"
                USD_IN_CONTAINER="${CONTAINER_PARTNET}/usd/${TARGET_INPUT}.usd"
            else
                HOST_USD_FILE="${HOST_PARTNET_DIR}/${TARGET_INPUT}/${TARGET_INPUT}.usd"
                USD_IN_CONTAINER="${CONTAINER_PARTNET}/${TARGET_INPUT}/${TARGET_INPUT}.usd"
            fi
            ;;
        *)
            echo "[ERROR] Unsupported USD_SOURCE_MODE=${USD_SOURCE_MODE}"
            echo "        Supported values: test_with_nonvisual, test_no_nonvisual, dataset_partnet"
            exit 1
            ;;
    esac
fi

if [[ ! -f "${HOST_USD_FILE}" ]]; then
    echo "[ERROR] USD not found: ${HOST_USD_FILE}"
    exit 1
fi

TARGET_STEM="$(basename "${HOST_USD_FILE}" .usd)"
OBJECT_OUTPUT_DIR="${HOST_OUTPUT_DIR}/${TARGET_STEM}"

echo "[Job] $(date) starting local camera render for ${TARGET_STEM}"
echo "[Job] Running on host: $(hostname)"
echo "[Job] Using script: ${SCRIPT_IN_CONTAINER}"
echo "[Job] USD source mode: ${USD_SOURCE_MODE}"
echo "[Job] Using USD: ${HOST_USD_FILE}"
echo "[Job] USD in container: ${USD_IN_CONTAINER}"
echo "[Job] Local output dir: ${OBJECT_OUTPUT_DIR}"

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
apptainer exec --nv \
    --home "${HOST_CACHE_DIR}" \
    --env ISAAC_ASSETS_PATH="${ASSETS_ROOT_PATH}" \
    -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
    -B "${HOST_TEST_ROOT}:${CONTAINER_TEST_ROOT}" \
    -B "${HOST_PARTNET_DIR}:${CONTAINER_PARTNET}" \
    -B "${HOST_MATERIAL_DIR}:${CONTAINER_MATERIAL}:ro" \
    -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
    -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
    -B "${HOST_ASSETS_DIR}:${CONTAINER_ASSETS}:ro" \
    -B "${HOST_KIT_CACHE_DIR}:/isaac-sim/kit/cache" \
    "${SIF_IMAGE}" \
    /isaac-sim/python.sh "${SCRIPT_IN_CONTAINER}" \
    --usd "${USD_IN_CONTAINER}" \
    --output-dir "${CONTAINER_OUTPUT}" \
    --lidars 0 \
    --warmup "${WARMUP}" \
    --cameras "${CAMERAS}" \
    --camera-distance "${CAMERA_DISTANCE}" \
    --camera-warmup "${CAMERA_WARMUP}" \
    --camera-ready-timeout "${CAMERA_READY_TIMEOUT}" \
    --camera-max-depth "${CAMERA_MAX_DEPTH}" \
    "${GROUND_ARGS[@]}" \
    "${DEBUG_ARGS[@]}"

echo "[Job] Finished at $(date)"
echo "[Job] Render outputs saved under: ${OBJECT_OUTPUT_DIR}"
