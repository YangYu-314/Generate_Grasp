#!/bin/bash
#SBATCH --job-name=generate_grasp_partnet_test
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=1
#SBATCH --tmp=20G

set -euo pipefail

# ================= CONFIG =================
SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATASET_DIR="/cluster/scratch/yangyu1/exports/dataset_partnet"

TEST_ID="${TEST_ID:-0001}"
GRIPPER_CONFIG="${GRIPPER_CONFIG:-franka_panda}"
NUM_GRASPS="${NUM_GRASPS:-64}"
MAX_NUM_ENVS="${MAX_NUM_ENVS:-64}"
USE_ACRONYM_GRASP_GUESS="${USE_ACRONYM_GRASP_GUESS:-1}"

HOST_OUTPUT_DIR="${HOST_OUTPUT_DIR:-/cluster/scratch/yangyu1/grasp_partnet_${GRIPPER_CONFIG}_test}"
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_grasp_partnet_test/${SLURM_JOB_ID}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_OUTPUT="/output"
CONTAINER_CACHE="/isaac_cache"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/datagen.py"
TASK_JSON_HOST="${HOST_CACHE_DIR}/task_single.json"
TASK_JSON_CONTAINER="${CONTAINER_CACHE}/task_single.json"

# ================= PRECHECK =================
OBJ_PATH_HOST="${HOST_DATASET_DIR}/${TEST_ID}/${TEST_ID}.obj"
USD_PATH_HOST="${HOST_DATASET_DIR}/${TEST_ID}/${TEST_ID}.usd"

if [ ! -f "${OBJ_PATH_HOST}" ]; then
    echo "Missing OBJ for TEST_ID=${TEST_ID}: ${OBJ_PATH_HOST}"
    exit 1
fi

if [ ! -f "${USD_PATH_HOST}" ]; then
    echo "Missing USD for TEST_ID=${TEST_ID}: ${USD_PATH_HOST}"
    exit 1
fi

echo "Smoke test object: ${TEST_ID}"
echo "OBJ: ${OBJ_PATH_HOST}"
echo "USD: ${USD_PATH_HOST}"
echo "Gripper: ${GRIPPER_CONFIG}"
echo "Num grasps: ${NUM_GRASPS}"
echo "Max envs: ${MAX_NUM_ENVS}"
echo "Use acronym sampler: ${USE_ACRONYM_GRASP_GUESS}"
echo "Output dir: ${HOST_OUTPUT_DIR}"
echo "Cache dir: ${HOST_CACHE_DIR}"

# ================= MKDIR =================
mkdir -p "${HOST_OUTPUT_DIR}"
mkdir -p "${HOST_CACHE_DIR}"
mkdir -p log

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

# ================= CMD =================
INNER_CMD="cd ${CONTAINER_CODE}/GraspDataGen && \
export HOME=${CONTAINER_CACHE} && \
export XDG_CACHE_HOME=${CONTAINER_CACHE}/xdg_cache && \
export WARP_CACHE_ROOT=${CONTAINER_CACHE}/warp_cache && \
export OMNI_USER_DATA_DIR=${CONTAINER_CACHE}/data && \
export OMNI_CACHE_DIR=${CONTAINER_CACHE}/cache && \
export OMNI_LOGS_DIR=${CONTAINER_CACHE}/logs && \
export GRASP_DATASET_DIR=${CONTAINER_OUTPUT} && \
/isaac-sim/python.sh ${SCRIPT_IN_CONTAINER} \
--gripper_config ${GRIPPER_CONFIG} \
--object_scales_json ${TASK_JSON_CONTAINER} \
--object_root ${CONTAINER_DATA} \
--num_grasps ${NUM_GRASPS} \
--max_num_envs ${MAX_NUM_ENVS} \
--sim_output_folder ${CONTAINER_OUTPUT}/datagen_sim_data \
--guess_output_folder ${CONTAINER_OUTPUT}/grasp_guess_data \
--overwrite_existing \
--output_failed_grasp_locations"

if [ "${USE_ACRONYM_GRASP_GUESS}" = "1" ]; then
    INNER_CMD="${INNER_CMD} --use_acronym_grasp_guess"
fi

# ================= RUN =================
MAX_ATTEMPTS=2
attempt=1
SLEEP_SEC=5

while true; do
  echo "$(date) [info] TEST_ID=${TEST_ID} attempt ${attempt} starting..."

  if apptainer exec --nv \
      -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
      -B "${HOST_DATASET_DIR}:${CONTAINER_DATA}" \
      -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
      -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
      "${SIF_IMAGE}" \
      /bin/bash -c "${INNER_CMD}"; then

      echo "$(date) [info] TEST_ID=${TEST_ID} attempt ${attempt} SUCCESS."
      break
  else
      status=$?
      echo "$(date) [warn] TEST_ID=${TEST_ID} attempt ${attempt} FAILED with code ${status}"

      if (( attempt >= MAX_ATTEMPTS )); then
        echo "$(date) [error] TEST_ID=${TEST_ID} failed after ${MAX_ATTEMPTS} attempts."
        exit 1
      fi

      sleep "${SLEEP_SEC}"
      attempt=$((attempt + 1))
  fi
done

echo "Job finished at $(date)"
