#!/bin/bash
#SBATCH --job-name=generate_grasp_partnet_acc_test
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=1
#SBATCH --tmp=20G

set -euo pipefail

SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATASET_DIR="/cluster/scratch/yangyu1/exports/dataset_partnet"

TEST_ID="${TEST_ID:-0001}"
GRIPPER_CONFIG="${GRIPPER_CONFIG:-franka_panda}"
TARGET_GRASPS="${TARGET_GRASPS:-2000}"
MAX_NUM_ENVS="${MAX_NUM_ENVS:-2000}"
MAX_GUESS_TRIES="${MAX_GUESS_TRIES:-200}"
MAX_GUESS_ROUNDS="${MAX_GUESS_ROUNDS:-5}"
FALLBACK_GUESS_ROUNDS="${FALLBACK_GUESS_ROUNDS:-5}"
USE_ACRONYM_GRASP_GUESS="${USE_ACRONYM_GRASP_GUESS:-1}"
DEBUG_GUESS_STATS="${DEBUG_GUESS_STATS:-1}"

HOST_OUTPUT_DIR="${HOST_OUTPUT_DIR:-/cluster/scratch/yangyu1/grasp_partnet_${GRIPPER_CONFIG}_test}"
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_grasp_partnet_acc_test/${SLURM_JOB_ID}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_OUTPUT="/output"
CONTAINER_CACHE="/isaac_cache"

ACCUMULATOR_SCRIPT="${CONTAINER_CODE}/pipeline/guess_accumulator.py"
GUESS_SCRIPT="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/grasp_guess.py"
SIM_SCRIPT="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/grasp_sim.py"
TASK_JSON_HOST="${HOST_CACHE_DIR}/task_single.json"
TASK_JSON_CONTAINER="${CONTAINER_CACHE}/task_single.json"

OBJ_PATH_HOST="${HOST_DATASET_DIR}/${TEST_ID}/${TEST_ID}.obj"
USD_PATH_HOST="${HOST_DATASET_DIR}/${TEST_ID}/${TEST_ID}.usd"

if [[ ! -f "${OBJ_PATH_HOST}" ]]; then
    echo "Missing OBJ for TEST_ID=${TEST_ID}: ${OBJ_PATH_HOST}"
    exit 1
fi

if [[ ! -f "${USD_PATH_HOST}" ]]; then
    echo "Missing USD for TEST_ID=${TEST_ID}: ${USD_PATH_HOST}"
    exit 1
fi

echo "Accumulate smoke test object: ${TEST_ID}"
echo "OBJ: ${OBJ_PATH_HOST}"
echo "USD: ${USD_PATH_HOST}"
echo "Gripper: ${GRIPPER_CONFIG}"
echo "Target grasps: ${TARGET_GRASPS}"
echo "Max envs: ${MAX_NUM_ENVS}"
echo "Max guess tries: ${MAX_GUESS_TRIES}"
echo "ACRONYM guess rounds: ${MAX_GUESS_ROUNDS}"
echo "Fallback guess rounds: ${FALLBACK_GUESS_ROUNDS}"
echo "Use acronym sampler: ${USE_ACRONYM_GRASP_GUESS}"
echo "Debug guess stats: ${DEBUG_GUESS_STATS}"
echo "Output dir: ${HOST_OUTPUT_DIR}"
echo "Cache dir: ${HOST_CACHE_DIR}"

mkdir -p "${HOST_OUTPUT_DIR}" "${HOST_CACHE_DIR}" log
mkdir -p "${HOST_CACHE_DIR}/user" \
         "${HOST_CACHE_DIR}/data" \
         "${HOST_CACHE_DIR}/cache" \
         "${HOST_CACHE_DIR}/logs" \
         "${HOST_CACHE_DIR}/server" \
         "${HOST_CACHE_DIR}/documents" \
         "${HOST_CACHE_DIR}/warp_cache" \
         "${HOST_CACHE_DIR}/xdg_cache"

printf '{"%s/%s.obj": 1.0}\n' "${TEST_ID}" "${TEST_ID}" > "${TASK_JSON_HOST}"
echo "Task JSON: ${TASK_JSON_HOST}"
cat "${TASK_JSON_HOST}"

FINAL_GUESS_YAML="${HOST_OUTPUT_DIR}/grasp_guess_data/${GRIPPER_CONFIG}/${TEST_ID}.yaml"
FINAL_SIM_YAML="${HOST_OUTPUT_DIR}/datagen_sim_data/${GRIPPER_CONFIG}/${TEST_ID}.yaml"

count_yaml_with_container() {
    local yaml_path="$1"
    local mode="$2"
    local container_yaml="/target.yaml"
    if [[ ! -f "${yaml_path}" ]]; then
        echo 0
        return 0
    fi
    apptainer exec \
        -B "${yaml_path}:${container_yaml}" \
        "${SIF_IMAGE}" \
        /isaac-sim/python.sh - <<'PY' "${container_yaml}" "${mode}"
import sys
from pathlib import Path
import yaml

path = Path(sys.argv[1])
mode = sys.argv[2]
if not path.exists():
    print(0)
    raise SystemExit(0)

data = yaml.safe_load(path.read_text()) or {}
grasps = data.get("grasps") or {}

if mode == "success_only":
    count = 0
    for grasp in grasps.values():
        if grasp.get("confidence", 1.0) != 0.0:
            count += 1
    print(count)
elif mode == "all":
    print(len(grasps))
else:
    raise SystemExit(f"unknown mode: {mode}")
PY
}

count_guess_grasps() {
    count_yaml_with_container "$1" "success_only"
}

count_total_grasps() {
    count_yaml_with_container "$1" "all"
}

report_counts() {
    local label="$1"
    local guess_count
    local sim_count
    guess_count="$(count_guess_grasps "${FINAL_GUESS_YAML}")"
    sim_count="$(count_total_grasps "${FINAL_SIM_YAML}")"
    echo "$(date) [info] ${label}: guess=${guess_count}, sim=${sim_count}"
}

build_inner_cmd() {
    local use_acronym="$1"
    local rounds="$2"
    local inner_cmd="cd ${CONTAINER_CODE} && \
export HOME=${CONTAINER_CACHE} && \
export XDG_CACHE_HOME=${CONTAINER_CACHE}/xdg_cache && \
export WARP_CACHE_ROOT=${CONTAINER_CACHE}/warp_cache && \
export OMNI_USER_DATA_DIR=${CONTAINER_CACHE}/data && \
export OMNI_CACHE_DIR=${CONTAINER_CACHE}/cache && \
export OMNI_LOGS_DIR=${CONTAINER_CACHE}/logs && \
export GRASP_GUESS_DEBUG_STATS=${DEBUG_GUESS_STATS} && \
/isaac-sim/python.sh ${ACCUMULATOR_SCRIPT} \
--task-json ${TASK_JSON_CONTAINER} \
--object-root ${CONTAINER_DATA} \
--output-root ${CONTAINER_OUTPUT} \
--guess-script ${GUESS_SCRIPT} \
--sim-script ${SIM_SCRIPT} \
--gripper-config ${GRIPPER_CONFIG} \
--target-grasps ${TARGET_GRASPS} \
--num-grasps ${TARGET_GRASPS} \
--max-num-envs ${MAX_NUM_ENVS} \
--max-guess-tries ${MAX_GUESS_TRIES} \
--max-rounds ${rounds}"
    if [[ "${use_acronym}" == "1" ]]; then
        inner_cmd="${inner_cmd} --use-acronym-grasp-guess"
    fi
    printf '%s' "${inner_cmd}"
}

run_stage() {
    local label="$1"
    local use_acronym="$2"
    local rounds="$3"
    local inner_cmd
    inner_cmd="$(build_inner_cmd "${use_acronym}" "${rounds}")"
    echo "$(date) [info] TEST_ID=${TEST_ID} stage=${label} use_acronym=${use_acronym} rounds=${rounds} starting..."
    apptainer exec --nv \
        -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
        -B "${HOST_DATASET_DIR}:${CONTAINER_DATA}" \
        -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
        -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
        "${SIF_IMAGE}" \
        /bin/bash -c "${inner_cmd}"
}

MAX_ATTEMPTS=2
attempt=1
SLEEP_SEC=5

while true; do
  echo "$(date) [info] TEST_ID=${TEST_ID} accumulate attempt ${attempt} starting..."

  stage_status=0
  if [[ "${USE_ACRONYM_GRASP_GUESS}" == "1" ]]; then
      run_stage "acronym" "1" "${MAX_GUESS_ROUNDS}" || stage_status=$?
      report_counts "after_acronym"

      guess_count="$(count_guess_grasps "${FINAL_GUESS_YAML}")"
      sim_count="$(count_total_grasps "${FINAL_SIM_YAML}")"
      if (( guess_count < TARGET_GRASPS )); then
          echo "$(date) [info] TEST_ID=${TEST_ID} switching to non-ACRONYM fallback..."
          stage_status=0
          run_stage "fallback_fingerpad" "0" "${FALLBACK_GUESS_ROUNDS}" || stage_status=$?
          report_counts "after_fallback"
      fi
  else
      run_stage "fingerpad_only" "0" "${MAX_GUESS_ROUNDS}" || stage_status=$?
      report_counts "after_fingerpad_only"
  fi

  guess_count="$(count_guess_grasps "${FINAL_GUESS_YAML}")"
  sim_count="$(count_total_grasps "${FINAL_SIM_YAML}")"
  if (( guess_count >= TARGET_GRASPS && sim_count >= TARGET_GRASPS )); then
      echo "$(date) [info] TEST_ID=${TEST_ID} accumulate attempt ${attempt} SUCCESS."
      break
  fi

  echo "$(date) [warn] TEST_ID=${TEST_ID} accumulate attempt ${attempt} incomplete: guess=${guess_count}, sim=${sim_count}, last_stage_status=${stage_status}"

  if (( attempt >= MAX_ATTEMPTS )); then
    echo "$(date) [error] TEST_ID=${TEST_ID} accumulate failed after ${MAX_ATTEMPTS} attempts."
    exit 1
  fi

  sleep "${SLEEP_SEC}"
  attempt=$((attempt + 1))
done

echo "Job finished at $(date)"
