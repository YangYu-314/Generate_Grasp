#!/bin/bash
#SBATCH --job-name=generate_grasp_partnet_fp
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0-244
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=rtx_4090:1
#SBATCH --tmp=20G

set -euo pipefail

# ================= CONFIG =================
SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATASET_DIR="/cluster/scratch/yangyu1/exports/dataset_partnet"
HOST_MANIFEST_JSON="${HOST_CODE_DIR}/pipeline/object_scales_partnet_export.json"

GRIPPER_CONFIG="${GRIPPER_CONFIG:-franka_panda}"
GRIPPER_OUTPUT_NAME="${GRIPPER_OUTPUT_NAME:-${GRIPPER_CONFIG}}"
HOST_OUTPUT_DIR="${HOST_OUTPUT_DIR:-/cluster/scratch/yangyu1/grasp_partnet_${GRIPPER_OUTPUT_NAME}_fingerpad}"
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_grasp_partnet/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

OBJECTS_PER_TASK="${OBJECTS_PER_TASK:-20}"
TARGET_GRASPS="${TARGET_GRASPS:-2000}"
MAX_NUM_ENVS="${MAX_NUM_ENVS:-2000}"
MAX_GUESS_TRIES="${MAX_GUESS_TRIES:-200}"
MAX_CHUNK_ROUNDS="${MAX_CHUNK_ROUNDS:-3}"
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

SIM_DIR_HOST="${HOST_OUTPUT_DIR}/datagen_sim_data/${GRIPPER_OUTPUT_NAME}"
GUESS_DIR_HOST="${HOST_OUTPUT_DIR}/grasp_guess_data/${GRIPPER_OUTPUT_NAME}"

# ================= HELPERS =================
count_grasps_in_yaml() {
    local yaml_file="$1"
    if [[ ! -f "${yaml_file}" ]]; then
        echo 0
        return
    fi
    awk '/^  grasp_/{count++} END{print count+0}' "${yaml_file}"
}

build_task_json() {
    local json_path="$1"
    shift
    python3 - "$json_path" "$@" <<'PY'
import json
import sys

json_path = sys.argv[1]
object_ids = sys.argv[2:]
payload = {f"{oid}/{oid}.obj": 1.0 for oid in object_ids}
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(payload, f)
    f.write("\n")
PY
}

mapfile -t OBJ_IDS < <(
    python3 - "${HOST_MANIFEST_JSON}" "${SLURM_ARRAY_TASK_ID}" "${OBJECTS_PER_TASK}" <<'PY'
import json
import sys

manifest_path = sys.argv[1]
task_id = int(sys.argv[2])
objects_per_task = int(sys.argv[3])

with open(manifest_path, "r", encoding="utf-8") as f:
    data = json.load(f)

ids = [key.split("/", 1)[0] for key in data.keys()]
start = task_id * objects_per_task
end = min(start + objects_per_task, len(ids))

for oid in ids[start:end]:
    print(oid)
PY
)

if (( ${#OBJ_IDS[@]} == 0 )); then
    echo "[SKIP] No objects assigned to task ${SLURM_ARRAY_TASK_ID}"
    exit 0
fi

# ================= PRECHECK =================
mkdir -p "${HOST_OUTPUT_DIR}" "${HOST_CACHE_DIR}" log
mkdir -p "${HOST_CACHE_DIR}/user" \
         "${HOST_CACHE_DIR}/data" \
         "${HOST_CACHE_DIR}/cache" \
         "${HOST_CACHE_DIR}/logs" \
         "${HOST_CACHE_DIR}/server" \
         "${HOST_CACHE_DIR}/documents" \
         "${HOST_CACHE_DIR}/warp_cache" \
         "${HOST_CACHE_DIR}/xdg_cache"

for oid in "${OBJ_IDS[@]}"; do
    if [[ ! -f "${HOST_DATASET_DIR}/${oid}/${oid}.obj" ]]; then
        echo "[ERROR] Missing OBJ: ${HOST_DATASET_DIR}/${oid}/${oid}.obj"
        exit 1
    fi
    if [[ ! -f "${HOST_DATASET_DIR}/${oid}/${oid}.usd" ]]; then
        echo "[ERROR] Missing USD: ${HOST_DATASET_DIR}/${oid}/${oid}.usd"
        exit 1
    fi
done

echo "Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Objects per task: ${OBJECTS_PER_TASK}"
echo "Assigned objects (${#OBJ_IDS[@]}): ${OBJ_IDS[*]}"
echo "Manifest: ${HOST_MANIFEST_JSON}"
echo "Dataset root: ${HOST_DATASET_DIR}"
echo "Output root: ${HOST_OUTPUT_DIR}"
echo "Cache dir: ${HOST_CACHE_DIR}"
echo "Gripper config: ${GRIPPER_CONFIG}"
echo "Gripper output name: ${GRIPPER_OUTPUT_NAME}"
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

pending_ids=( "${OBJ_IDS[@]}" )

for (( round=1; round<=MAX_CHUNK_ROUNDS; round++ )); do
    if (( ${#pending_ids[@]} == 0 )); then
        break
    fi

    echo "$(date) [info] Round ${round}/${MAX_CHUNK_ROUNDS} pending (${#pending_ids[@]}): ${pending_ids[*]}"
    build_task_json "${TASK_JSON_HOST}" "${pending_ids[@]}"
    echo "$(date) [info] Task JSON => ${TASK_JSON_HOST}"
    cat "${TASK_JSON_HOST}"

    attempt=1
    while true; do
        echo "$(date) [info] Round ${round} container attempt ${attempt}/${MAX_CONTAINER_ATTEMPTS} starting..."

        if apptainer exec --nv \
            -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
            -B "${HOST_DATASET_DIR}:${CONTAINER_DATA}" \
            -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
            -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
            "${SIF_IMAGE}" \
            /bin/bash -c "${INNER_CMD}"; then
            echo "$(date) [info] Round ${round} container attempt ${attempt} SUCCESS."
            break
        fi

        status=$?
        echo "$(date) [warn] Round ${round} container attempt ${attempt} FAILED with code ${status}"
        if (( attempt >= MAX_CONTAINER_ATTEMPTS )); then
            echo "$(date) [error] Round ${round} failed after ${MAX_CONTAINER_ATTEMPTS} container attempts."
            exit 1
        fi

        sleep "${SLEEP_SEC}"
        attempt=$((attempt + 1))
    done

    next_pending=()
    for oid in "${pending_ids[@]}"; do
        guess_yaml="${GUESS_DIR_HOST}/${oid}.yaml"
        sim_yaml="${SIM_DIR_HOST}/${oid}.yaml"
        guess_count=$(count_grasps_in_yaml "${guess_yaml}")
        sim_count=$(count_grasps_in_yaml "${sim_yaml}")

        echo "$(date) [check] ${oid}: guess=${guess_count}, sim=${sim_count}, target=${TARGET_GRASPS}"

        if (( guess_count < TARGET_GRASPS || sim_count < TARGET_GRASPS )); then
            next_pending+=( "${oid}" )
        fi
    done

    if (( ${#next_pending[@]} == 0 )); then
        echo "$(date) [info] Task ${SLURM_ARRAY_TASK_ID} complete after round ${round}."
        pending_ids=()
        break
    fi

    echo "$(date) [warn] Round ${round} incomplete objects (${#next_pending[@]}): ${next_pending[*]}"
    pending_ids=( "${next_pending[@]}" )
done

if (( ${#pending_ids[@]} > 0 )); then
    echo "$(date) [error] Task ${SLURM_ARRAY_TASK_ID} still incomplete after ${MAX_CHUNK_ROUNDS} rounds: ${pending_ids[*]}"
    exit 1
fi

echo "Job finished at $(date)"
