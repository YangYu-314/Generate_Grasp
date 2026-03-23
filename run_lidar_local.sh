#!/bin/bash
# Run LiDAR generation locally using the pip-installed Isaac Sim env.
# Usage: bash run_lidar_local.sh
set -euo pipefail

# ================= Paths =================
PYTHON="/scratch2/yangyu/env_isaaclab/bin/python"
CODE_DIR="/scratch2/yangyu/Generate_Grasp"
TEST_USD="${CODE_DIR}/test_output_convert_assets_legacy_realmdl_rerun/usd/test.usd"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_ROOT="${CODE_DIR}/test_output_local_runs"
OUTPUT_DIR="${OUTPUT_ROOT}/${RUN_STAMP}"
LOG_DIR="${CODE_DIR}/log"

# ================= Headless env =================
export OMNI_FORCE_HEADLESS="1"
export OMNI_CODE_RUNNER_NO_GUI="1"
export DISPLAY=""

# Cache dirs - use a fresh per-run .omni tree to match the stable repeated experiments
export OMNI_USER_DATA_DIR="${OUTPUT_DIR}/.omni/data"
export OMNI_CACHE_DIR="${OUTPUT_DIR}/.omni/cache"
export OMNI_LOGS_DIR="${OUTPUT_DIR}/.omni/logs"

# ================= Sanity checks =================
if [ ! -f "${PYTHON}" ]; then
    echo "[ERROR] Python not found: ${PYTHON}"
    exit 1
fi
if [ ! -f "${TEST_USD}" ]; then
    echo "[ERROR] USD not found: ${TEST_USD}"
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${LOG_DIR}"

LOGFILE="${LOG_DIR}/lidar_local_${RUN_STAMP}.log"
echo "[$(date)] Starting local LiDAR generation"
echo "  Python  : ${PYTHON}"
echo "  USD     : ${TEST_USD}"
echo "  Output  : ${OUTPUT_DIR}"
echo "  Log     : ${LOGFILE}"

# ================= Run =================
"${PYTHON}" "${CODE_DIR}/Generator/usd_dataset.py" \
    --usd "${TEST_USD}" \
    --output-dir "${OUTPUT_DIR}" \
    --lidars 12 \
    --frames 200 \
    --warmup 10 \
    --lidar-distance 0.6 \
    --visualize \
    --save-debug-stage \
    2>&1 | tee "${LOGFILE}"

echo "[$(date)] Done. Check output in ${OUTPUT_DIR}"
