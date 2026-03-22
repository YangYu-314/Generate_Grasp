#!/bin/bash
#SBATCH --job-name=generate_grasp_partnet_acc
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0-244
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=rtx_4090:1
#SBATCH --tmp=20G

set -euo pipefail

SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATASET_DIR="/cluster/scratch/yangyu1/exports/dataset_partnet"
HOST_MANIFEST_JSON="${HOST_CODE_DIR}/pipeline/object_scales_partnet_export.json"

GRIPPER_CONFIG="${GRIPPER_CONFIG:-franka_panda}"
GRIPPER_OUTPUT_NAME="${GRIPPER_OUTPUT_NAME:-${GRIPPER_CONFIG}}"
HOST_OUTPUT_DIR="${HOST_OUTPUT_DIR:-/cluster/scratch/yangyu1/grasp_partnet_${GRIPPER_OUTPUT_NAME}}"
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_grasp_partnet_acc/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

OBJECTS_PER_TASK="${OBJECTS_PER_TASK:-20}"
TARGET_GRASPS="${TARGET_GRASPS:-2000}"
MAX_NUM_ENVS="${MAX_NUM_ENVS:-2000}"
MAX_GUESS_TRIES="${MAX_GUESS_TRIES:-200}"
MAX_GUESS_ROUNDS="${MAX_GUESS_ROUNDS:-3}"
FALLBACK_GUESS_ROUNDS="${FALLBACK_GUESS_ROUNDS:-3}"
USE_ACRONYM_GRASP_GUESS="${USE_ACRONYM_GRASP_GUESS:-1}"
DEBUG_GUESS_STATS="${DEBUG_GUESS_STATS:-0}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_OUTPUT="/output"
CONTAINER_CACHE="/isaac_cache"

ACCUMULATOR_SCRIPT="${CONTAINER_CODE}/pipeline/guess_accumulator.py"
GUESS_SCRIPT="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/grasp_guess.py"
SIM_SCRIPT="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/grasp_sim.py"
TASK_JSON_HOST="${HOST_CACHE_DIR}/task_chunk.json"
TASK_JSON_CONTAINER="${CONTAINER_CACHE}/task_chunk.json"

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
echo "Assigned objects (${#OBJ_IDS[@]}): ${OBJ_IDS[*]}"
echo "Manifest: ${HOST_MANIFEST_JSON}"
echo "Dataset root: ${HOST_DATASET_DIR}"
echo "Output root: ${HOST_OUTPUT_DIR}"
echo "Cache dir: ${HOST_CACHE_DIR}"
echo "Gripper config: ${GRIPPER_CONFIG}"
echo "Target grasps: ${TARGET_GRASPS}"
echo "Max envs: ${MAX_NUM_ENVS}"
echo "Max guess tries: ${MAX_GUESS_TRIES}"
echo "ACRONYM guess rounds: ${MAX_GUESS_ROUNDS}"
echo "Fallback guess rounds: ${FALLBACK_GUESS_ROUNDS}"
echo "Use acronym sampler: ${USE_ACRONYM_GRASP_GUESS}"
echo "Debug guess stats: ${DEBUG_GUESS_STATS}"

build_task_json "${TASK_JSON_HOST}" "${OBJ_IDS[@]}"
echo "$(date) [info] Task JSON => ${TASK_JSON_HOST}"
cat "${TASK_JSON_HOST}"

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
    echo "$(date) [info] task=${SLURM_ARRAY_TASK_ID} stage=${label} use_acronym=${use_acronym} rounds=${rounds} starting..."
    apptainer exec --nv \
        -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
        -B "${HOST_DATASET_DIR}:${CONTAINER_DATA}" \
        -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
        -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
        "${SIF_IMAGE}" \
        /bin/bash -c "${inner_cmd}"
}

report_counts() {
    local label="$1"
    local complete=0
    local guess_incomplete=0
    local sim_incomplete=0
    for oid in "${OBJ_IDS[@]}"; do
        local guess_yaml="${HOST_OUTPUT_DIR}/grasp_guess_data/${GRIPPER_CONFIG}/${oid}.yaml"
        local sim_yaml="${HOST_OUTPUT_DIR}/datagen_sim_data/${GRIPPER_CONFIG}/${oid}.yaml"
        local guess_count
        local sim_count
        guess_count="$(count_guess_grasps "${guess_yaml}")"
        sim_count="$(count_total_grasps "${sim_yaml}")"
        if (( guess_count >= TARGET_GRASPS && sim_count >= TARGET_GRASPS )); then
            complete=$((complete + 1))
        elif (( guess_count >= TARGET_GRASPS )); then
            sim_incomplete=$((sim_incomplete + 1))
        else
            guess_incomplete=$((guess_incomplete + 1))
        fi
    done
    echo "$(date) [info] ${label}: complete=${complete}, guess_incomplete=${guess_incomplete}, sim_incomplete=${sim_incomplete}"
}

stage_status=0
if [[ "${USE_ACRONYM_GRASP_GUESS}" == "1" ]]; then
    run_stage "acronym" "1" "${MAX_GUESS_ROUNDS}" || stage_status=$?
    report_counts "after_acronym"

    need_fallback=0
    for oid in "${OBJ_IDS[@]}"; do
        guess_yaml="${HOST_OUTPUT_DIR}/grasp_guess_data/${GRIPPER_CONFIG}/${oid}.yaml"
        guess_count="$(count_guess_grasps "${guess_yaml}")"
        if (( guess_count < TARGET_GRASPS )); then
            need_fallback=1
            break
        fi
    done

    if (( need_fallback == 1 )); then
        echo "$(date) [info] task=${SLURM_ARRAY_TASK_ID} switching to non-ACRONYM fallback..."
        stage_status=0
        run_stage "fallback_fingerpad" "0" "${FALLBACK_GUESS_ROUNDS}" || stage_status=$?
        report_counts "after_fallback"
    fi
else
    run_stage "fingerpad_only" "0" "${MAX_GUESS_ROUNDS}" || stage_status=$?
    report_counts "after_fingerpad_only"
fi

if (( stage_status != 0 )); then
    exit "${stage_status}"
fi

echo "Job finished at $(date)"
