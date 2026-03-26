#!/usr/bin/env bash
set -euo pipefail

CODE_DIR="/scratch2/yangyu/Generate_Grasp"
PYTHON_BIN="/scratch2/yangyu/env_isaaclab/bin/python"
GENERATOR_SCRIPT="${CODE_DIR}/Generator/usd_dataset.py"

DATASET_ROOT="${DATASET_ROOT:-/scratch2/yangyu/dataset_partnet}"
LIDAR_OUTPUT_ROOT="${LIDAR_OUTPUT_ROOT:-/scratch2/yangyu/lidar_output_dataset_usd}"
LOG_ROOT="${LOG_ROOT:-${CODE_DIR}/log/partnet_dataset_lidar}"
RUNTIME_ROOT="${RUNTIME_ROOT:-${LIDAR_OUTPUT_ROOT}/.omni_runs}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
RUN_LOG_ROOT="${LOG_ROOT}/${RUN_TAG}"
STATUS_ROOT="${RUN_LOG_ROOT}/status"
MAX_PROCS="${MAX_PROCS:-4}"
FORCE="${FORCE:-0}"
IDS_FILE="${IDS_FILE:-}"
IDS="${IDS:-}"
LIMIT="${LIMIT:-0}"
START_INDEX="${START_INDEX:-0}"
LIDARS="${LIDARS:-12}"
FRAMES="${FRAMES:-200}"
WARMUP="${WARMUP:-10}"
LIDAR_DISTANCE="${LIDAR_DISTANCE:-0.6}"
SAVE_FORMAT="${SAVE_FORMAT:-npz}"
VISUALIZE="${VISUALIZE:-0}"
SAVE_DEBUG_STAGE="${SAVE_DEBUG_STAGE:-0}"

mkdir -p "${LIDAR_OUTPUT_ROOT}" "${LOG_ROOT}" "${RUN_LOG_ROOT}" "${STATUS_ROOT}" "${RUNTIME_ROOT}/${RUN_TAG}"

collect_ids() {
  if [[ -n "${IDS}" ]]; then
    printf '%s
' ${IDS}
    return
  fi

  if [[ -n "${IDS_FILE}" ]]; then
    awk 'NF {print $1}' "${IDS_FILE}"
    return
  fi

  find "${DATASET_ROOT}" -mindepth 1 -maxdepth 1 -type d -printf '%f
' | sort | while read -r oid; do
    [[ -f "${DATASET_ROOT}/${oid}/${oid}.usd" ]] && printf '%s
' "${oid}"
  done
}

mapfile -t ALL_IDS < <(collect_ids)
if [[ "${START_INDEX}" -gt 0 ]]; then
  ALL_IDS=("${ALL_IDS[@]:${START_INDEX}}")
fi
if [[ "${LIMIT}" -gt 0 ]]; then
  ALL_IDS=("${ALL_IDS[@]:0:${LIMIT}}")
fi
if [[ "${#ALL_IDS[@]}" -eq 0 ]]; then
  echo "[Error] No object IDs selected."
  exit 1
fi

printf '%s
' "${ALL_IDS[@]}" > "${RUN_LOG_ROOT}/ids.txt"

echo "[DirectLiDAR] objects=${#ALL_IDS[@]} max_procs=${MAX_PROCS} run_tag=${RUN_TAG}"
echo "[DirectLiDAR] dataset_root=${DATASET_ROOT}"
echo "[DirectLiDAR] lidar_output_root=${LIDAR_OUTPUT_ROOT}"
echo "[DirectLiDAR] run_log_root=${RUN_LOG_ROOT}"

action_lidar_one() {
  local oid="$1"
  local usd_path="${DATASET_ROOT}/${oid}/${oid}.usd"
  local run_root="${LIDAR_OUTPUT_ROOT}/${oid}"
  local npz_out="${run_root}/${oid}/${oid}.${SAVE_FORMAT}"
  local log_file="${RUN_LOG_ROOT}/${oid}.log"
  local omni_root="${RUNTIME_ROOT}/${RUN_TAG}/${oid}"
  local status_file="${STATUS_ROOT}/${oid}.status"
  local rc=0

  if [[ ! -f "${usd_path}" ]]; then
    echo "missing_usd" > "${status_file}"
    echo "[Skip] ${oid} missing USD: ${usd_path}"
    return 0
  fi

  if [[ "${FORCE}" != "1" && -f "${npz_out}" ]]; then
    echo "skipped_existing" > "${status_file}"
    echo "[Skip] ${oid} already has output"
    return 0
  fi

  mkdir -p "${run_root}" "${omni_root}/data" "${omni_root}/cache" "${omni_root}/logs"

  cmd=(
    "${PYTHON_BIN}" "${GENERATOR_SCRIPT}"
    --usd "${usd_path}"
    --output-dir "${run_root}"
    --lidars "${LIDARS}"
    --frames "${FRAMES}"
    --warmup "${WARMUP}"
    --lidar-distance "${LIDAR_DISTANCE}"
    --save-format "${SAVE_FORMAT}"
  )

  if [[ "${VISUALIZE}" == "1" ]]; then
    cmd+=(--visualize)
  fi
  if [[ "${SAVE_DEBUG_STAGE}" == "1" ]]; then
    cmd+=(--save-debug-stage)
  fi

  echo "[Run] ${oid}"
  if OMNI_FORCE_HEADLESS=1     OMNI_CODE_RUNNER_NO_GUI=1     DISPLAY=''     OMNI_USER_DATA_DIR="${omni_root}/data"     OMNI_CACHE_DIR="${omni_root}/cache"     OMNI_LOGS_DIR="${omni_root}/logs"     "${cmd[@]}" > "${log_file}" 2>&1; then
    if [[ -f "${npz_out}" ]]; then
      echo "success" > "${status_file}"
    else
      echo "finished_no_output" > "${status_file}"
    fi
  else
    rc=$?
    echo "failed:${rc}" > "${status_file}"
  fi

  return 0
}

active=0
for oid in "${ALL_IDS[@]}"; do
  action_lidar_one "${oid}" &
  active=$((active + 1))
  if [[ "${active}" -ge "${MAX_PROCS}" ]]; then
    if ! wait -n; then
      :
    fi
    active=$((active - 1))
  fi
done
while [[ "${active}" -gt 0 ]]; do
  if ! wait -n; then
    :
  fi
  active=$((active - 1))
done

success_count=0
failed_count=0
skipped_count=0
missing_count=0
no_output_count=0
: > "${RUN_LOG_ROOT}/success_ids.txt"
: > "${RUN_LOG_ROOT}/failed_ids.txt"
for oid in "${ALL_IDS[@]}"; do
  status_file="${STATUS_ROOT}/${oid}.status"
  status="missing_status"
  [[ -f "${status_file}" ]] && status="$(cat "${status_file}")"
  case "${status}" in
    success)
      success_count=$((success_count + 1))
      echo "${oid}" >> "${RUN_LOG_ROOT}/success_ids.txt"
      ;;
    skipped_existing)
      skipped_count=$((skipped_count + 1))
      ;;
    missing_usd)
      missing_count=$((missing_count + 1))
      echo "${oid} missing_usd" >> "${RUN_LOG_ROOT}/failed_ids.txt"
      ;;
    finished_no_output|missing_status)
      no_output_count=$((no_output_count + 1))
      echo "${oid} ${status}" >> "${RUN_LOG_ROOT}/failed_ids.txt"
      ;;
    *)
      failed_count=$((failed_count + 1))
      echo "${oid} ${status}" >> "${RUN_LOG_ROOT}/failed_ids.txt"
      ;;
  esac
done

echo "[DirectLiDAR] Done. Outputs under ${LIDAR_OUTPUT_ROOT}"
echo "[DirectLiDAR] Logs under ${RUN_LOG_ROOT}"
echo "[DirectLiDAR] success=${success_count} skipped=${skipped_count} failed=${failed_count} no_output=${no_output_count} missing_usd=${missing_count}"
