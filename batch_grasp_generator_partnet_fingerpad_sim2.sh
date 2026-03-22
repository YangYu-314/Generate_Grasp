#!/bin/bash
#SBATCH --job-name=generate_grasp_partnet_fp_sim2
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0-1
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=rtx_4090:1
#SBATCH --tmp=20G

set -euo pipefail

SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"
HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATASET_DIR="/cluster/scratch/yangyu1/exports/dataset_partnet"
GRIPPER_CONFIG="${GRIPPER_CONFIG:-franka_panda}"
GRIPPER_OUTPUT_NAME="${GRIPPER_OUTPUT_NAME:-${GRIPPER_CONFIG}}"
HOST_OUTPUT_DIR="${HOST_OUTPUT_DIR:-/cluster/scratch/yangyu1/grasp_partnet_${GRIPPER_OUTPUT_NAME}_fingerpad}"
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_grasp_partnet_fp_sim2/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
MAX_NUM_ENVS="${MAX_NUM_ENVS:-256}"
SLEEP_SEC="${SLEEP_SEC:-5}"
MAX_CONTAINER_ATTEMPTS="${MAX_CONTAINER_ATTEMPTS:-2}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_OUTPUT="/output"
CONTAINER_CACHE="/isaac_cache"
CONTAINER_SIM_ROOT="/simout"

SIM_SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/grasp_sim.py"
SIM_DIR_HOST="${HOST_OUTPUT_DIR}/datagen_sim_data/${GRIPPER_OUTPUT_NAME}"
GUESS_DIR_HOST="${HOST_OUTPUT_DIR}/grasp_guess_data/${GRIPPER_OUTPUT_NAME}"
LEGACY_SIM_DIR_HOST="${HOST_OUTPUT_DIR}/grasp_sim_data/${GRIPPER_OUTPUT_NAME}"

mapfile -t OBJ_IDS < <(
    python3 - "${SLURM_ARRAY_TASK_ID}" <<'PY'
import sys
ids = ['3161', '3250']
task_id = int(sys.argv[1])
if 0 <= task_id < len(ids):
    print(ids[task_id])
PY
)

if (( ${#OBJ_IDS[@]} == 0 )); then
    echo "[SKIP] No object assigned to task ${SLURM_ARRAY_TASK_ID}"
    exit 0
fi
OID="${OBJ_IDS[0]}"

mkdir -p "${HOST_OUTPUT_DIR}" "${HOST_CACHE_DIR}" log
mkdir -p "${HOST_CACHE_DIR}/user" \
         "${HOST_CACHE_DIR}/data" \
         "${HOST_CACHE_DIR}/cache" \
         "${HOST_CACHE_DIR}/logs" \
         "${HOST_CACHE_DIR}/server" \
         "${HOST_CACHE_DIR}/documents" \
         "${HOST_CACHE_DIR}/warp_cache" \
         "${HOST_CACHE_DIR}/xdg_cache"

GUESS_FILE_HOST="${GUESS_DIR_HOST}/${OID}.yaml"
SIM_FILE_HOST="${SIM_DIR_HOST}/${OID}.yaml"
LEGACY_SIM_FILE_HOST="${LEGACY_SIM_DIR_HOST}/${OID}.yaml"
OBJ_HOST="${HOST_DATASET_DIR}/${OID}/${OID}.obj"
USD_HOST="${HOST_DATASET_DIR}/${OID}/${OID}.usd"

if [[ ! -f "${GUESS_FILE_HOST}" ]]; then
    echo "[ERROR] Missing guess file: ${GUESS_FILE_HOST}"
    exit 1
fi
if [[ ! -f "${OBJ_HOST}" || ! -f "${USD_HOST}" ]]; then
    echo "[ERROR] Missing asset for ${OID}"
    exit 1
fi

rm -f "${SIM_FILE_HOST}" "${LEGACY_SIM_FILE_HOST}"

echo "Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Object: ${OID}"
echo "Guess file: ${GUESS_FILE_HOST}"
echo "Output root: ${HOST_OUTPUT_DIR}"
echo "Max envs: ${MAX_NUM_ENVS}"

INNER_CMD="cd ${CONTAINER_CODE}/GraspDataGen && \
export HOME=${CONTAINER_CACHE} && \
export XDG_CACHE_HOME=${CONTAINER_CACHE}/xdg_cache && \
export WARP_CACHE_ROOT=${CONTAINER_CACHE}/warp_cache && \
export OMNI_USER_DATA_DIR=${CONTAINER_CACHE}/data && \
export OMNI_CACHE_DIR=${CONTAINER_CACHE}/cache && \
export OMNI_LOGS_DIR=${CONTAINER_CACHE}/logs && \
export GRASP_DATASET_DIR=${CONTAINER_SIM_ROOT} && \
/isaac-sim/python.sh ${SIM_SCRIPT_IN_CONTAINER} \
--gripper_config ${GRIPPER_CONFIG} \
--grasp_file ${CONTAINER_OUTPUT}/grasp_guess_data/${GRIPPER_OUTPUT_NAME}/${OID}.yaml \
--object_file ${CONTAINER_DATA}/${OID}/${OID}.obj \
--object_scale 1.0 \
--max_num_envs ${MAX_NUM_ENVS} \
--output_failed_grasp_locations"

attempt=1
while true; do
    echo "$(date) [info] Sim container attempt ${attempt}/${MAX_CONTAINER_ATTEMPTS} starting..."
    if apptainer exec --nv \
        -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
        -B "${HOST_DATASET_DIR}:${CONTAINER_DATA}" \
        -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
        -B "${HOST_OUTPUT_DIR}:${CONTAINER_SIM_ROOT}" \
        -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
        "${SIF_IMAGE}" \
        /bin/bash -c "${INNER_CMD}"; then
        echo "$(date) [info] Sim container attempt ${attempt} SUCCESS."
        break
    fi
    status=$?
    echo "$(date) [warn] Sim container attempt ${attempt} FAILED with code ${status}"
    if (( attempt >= MAX_CONTAINER_ATTEMPTS )); then
        echo "$(date) [error] Sim failed after ${MAX_CONTAINER_ATTEMPTS} container attempts."
        exit 1
    fi
    sleep "${SLEEP_SEC}"
    attempt=$((attempt + 1))
done

if [[ -f "${LEGACY_SIM_FILE_HOST}" ]]; then
    mkdir -p "${SIM_DIR_HOST}"
    mv -f "${LEGACY_SIM_FILE_HOST}" "${SIM_FILE_HOST}"
fi

if [[ ! -f "${SIM_FILE_HOST}" ]]; then
    echo "[ERROR] Expected sim output missing: ${SIM_FILE_HOST}"
    exit 1
fi

sim_count=$(awk '/^  grasp_/{count++} END{print count+0}' "${SIM_FILE_HOST}")
echo "[check] ${OID}: sim=${sim_count}"
echo "Job finished at $(date)"
