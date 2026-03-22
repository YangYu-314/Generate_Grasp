#!/bin/bash
#SBATCH --job-name=generate_grasp_partnet_fp_redo2
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0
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
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_grasp_partnet_fp_redo2/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
HOST_KIT_CACHE_DIR="${HOST_CACHE_DIR}/kit-cache"

TARGET_GRASPS="${TARGET_GRASPS:-2000}"
MAX_NUM_ENVS="${MAX_NUM_ENVS:-256}"
MAX_GUESS_TRIES="${MAX_GUESS_TRIES:-300}"
MAX_CONTAINER_ATTEMPTS="${MAX_CONTAINER_ATTEMPTS:-2}"
SLEEP_SEC="${SLEEP_SEC:-5}"
USE_ACRONYM_GRASP_GUESS="${USE_ACRONYM_GRASP_GUESS:-0}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_OUTPUT="/output"
CONTAINER_CACHE="/isaac_cache"
SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/datagen.py"
TASK_JSON_HOST="${HOST_CACHE_DIR}/task_chunk.json"
TASK_JSON_CONTAINER="${CONTAINER_CACHE}/task_chunk.json"

mapfile -t OBJ_IDS < <(
    python3 - "${SLURM_ARRAY_TASK_ID}" <<'PY'
import sys
ids = ['3161']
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
         "${HOST_CACHE_DIR}/xdg_cache" \
         "${HOST_KIT_CACHE_DIR}"

for ext in obj usd; do
    if [[ ! -f "${HOST_DATASET_DIR}/${OID}/${OID}.${ext}" ]]; then
        echo "[ERROR] Missing ${ext^^}: ${HOST_DATASET_DIR}/${OID}/${OID}.${ext}"
        exit 1
    fi
done

python3 - "${TASK_JSON_HOST}" "${OID}" <<'PY'
import json
import sys
json_path = sys.argv[1]
oid = sys.argv[2]
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump({f"{oid}/{oid}.obj": 1.0}, f)
    f.write("\n")
PY

echo "Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Object: ${OID}"
echo "Task JSON: ${TASK_JSON_HOST}"
echo "Output root: ${HOST_OUTPUT_DIR}"
echo "Gripper: ${GRIPPER_CONFIG}"
echo "Target grasps: ${TARGET_GRASPS}"
echo "Max envs: ${MAX_NUM_ENVS}"
echo "Max guess tries: ${MAX_GUESS_TRIES}"
echo "Use acronym sampler: ${USE_ACRONYM_GRASP_GUESS}"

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
--num_grasps ${TARGET_GRASPS} \
--max_num_envs ${MAX_NUM_ENVS} \
--max_guess_tries ${MAX_GUESS_TRIES} \
--sim_output_folder ${CONTAINER_OUTPUT}/datagen_sim_data \
--guess_output_folder ${CONTAINER_OUTPUT}/grasp_guess_data \
--overwrite_existing \
--output_failed_grasp_locations"

if [[ "${USE_ACRONYM_GRASP_GUESS}" == "1" ]]; then
    INNER_CMD="${INNER_CMD} --use_acronym_grasp_guess"
fi

attempt=1
while true; do
    echo "$(date) [info] Datagen container attempt ${attempt}/${MAX_CONTAINER_ATTEMPTS} starting..."
    if apptainer exec --nv \
        -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
        -B "${HOST_DATASET_DIR}:${CONTAINER_DATA}" \
        -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
        -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
        -B "${HOST_KIT_CACHE_DIR}:/isaac-sim/kit/cache" \
        "${SIF_IMAGE}" \
        /bin/bash -c "${INNER_CMD}"; then
        echo "$(date) [info] Datagen container attempt ${attempt} SUCCESS."
        break
    fi
    status=$?
    echo "$(date) [warn] Datagen container attempt ${attempt} FAILED with code ${status}"
    if (( attempt >= MAX_CONTAINER_ATTEMPTS )); then
        echo "$(date) [error] Datagen failed after ${MAX_CONTAINER_ATTEMPTS} attempts."
        exit 1
    fi
    sleep "${SLEEP_SEC}"
    attempt=$((attempt + 1))
done

GUESS_FILE_HOST="${HOST_OUTPUT_DIR}/grasp_guess_data/${GRIPPER_OUTPUT_NAME}/${OID}.yaml"
SIM_FILE_HOST="${HOST_OUTPUT_DIR}/datagen_sim_data/${GRIPPER_OUTPUT_NAME}/${OID}.yaml"

guess_count=0
sim_count=0
[[ -f "${GUESS_FILE_HOST}" ]] && guess_count=$(awk '/^  grasp_/{count++} END{print count+0}' "${GUESS_FILE_HOST}")
[[ -f "${SIM_FILE_HOST}" ]] && sim_count=$(awk '/^  grasp_/{count++} END{print count+0}' "${SIM_FILE_HOST}")

echo "[check] ${OID}: guess=${guess_count}, sim=${sim_count}"
if (( guess_count < TARGET_GRASPS || sim_count < TARGET_GRASPS )); then
    echo "[ERROR] ${OID} still incomplete after datagen rerun."
    exit 1
fi

echo "Job finished at $(date)"
