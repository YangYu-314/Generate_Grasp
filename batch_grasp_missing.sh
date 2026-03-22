#!/bin/bash
#SBATCH --job-name=generate_grasp_missing_rotate_onrobot
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0-20
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=rtx_4090:1
#SBATCH --tmp=20G

set -euo pipefail

# ================= RANGE =================
START_ID=0
END_ID=3040

# ================= CONFIG =================
SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATASET_DIR="/cluster/scratch/yangyu1/dataset_obj"
HOST_OUTPUT_DIR="/cluster/scratch/yangyu1/grasp_rotate_onrobot"

# 每个 task 一个 cache
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_grasp_missing/${SLURM_ARRAY_TASK_ID}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_OUTPUT="/output"
CONTAINER_CACHE="/isaac_cache"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/datagen.py"

# ================= MKDIR =================
mkdir -p "${HOST_OUTPUT_DIR}" "${HOST_CACHE_DIR}" log
mkdir -p "${HOST_CACHE_DIR}/user" \
         "${HOST_CACHE_DIR}/data" \
         "${HOST_CACHE_DIR}/cache" \
         "${HOST_CACHE_DIR}/logs" \
         "${HOST_CACHE_DIR}/server" \
         "${HOST_CACHE_DIR}/documents" \
         "${HOST_CACHE_DIR}/warp_cache" \
         "${HOST_CACHE_DIR}/xdg_cache" \
         "${HOST_CACHE_DIR}/tmp_json"

CHECK_DIR_HOST="${HOST_OUTPUT_DIR}/datagen_sim_data/onrobot_rg6"

echo "[INFO] Scanning YAML under: ${CHECK_DIR_HOST}"

missing_list=$(
  awk -v s="$START_ID" -v e="$END_ID" '
    BEGIN { for (i=s; i<=e; i++) present[i]=0 }
    /^[0-9]+\.ya?ml$/ {
      sub(/\.ya?ml$/, "", $0)
      id = $0 + 0
      if (id >= s && id <= e) present[id]=1
    }
    END { for (i=s; i<=e; i++) if (!present[i]) print i }
  ' < <(
    find "$CHECK_DIR_HOST" -maxdepth 1 -type f \( -name "*.yaml" -o -name "*.yml" \) -printf "%f\n"
  )
)

missing_count=$(printf '%s\n' "$missing_list" | sed '/^$/d' | wc -l)
echo "[INFO] missing_count=${missing_count}"

mapfile -t MISSING_IDS < <(printf '%s\n' "$missing_list" | sed '/^$/d')

TOTAL=${#MISSING_IDS[@]}
echo "[INFO] TOTAL missing IDs=${TOTAL}"

# ================= SLICE BY ARRAY TASK =================
N_TASKS=$((SLURM_ARRAY_TASK_MAX - SLURM_ARRAY_TASK_MIN + 1))
TASK_ID="${SLURM_ARRAY_TASK_ID}"
PER_TASK=$(( (TOTAL + N_TASKS - 1) / N_TASKS ))

START_IDX=$(( TASK_ID * PER_TASK ))
END_IDX=$(( START_IDX + PER_TASK - 1 ))
if (( START_IDX >= TOTAL )); then
  echo "[SKIP] Task ${TASK_ID}: START_IDX=${START_IDX} >= TOTAL=${TOTAL}"
  exit 0
fi
if (( END_IDX >= TOTAL )); then END_IDX=$(( TOTAL - 1 )); fi

LEN=$(( END_IDX - START_IDX + 1 ))
OBJ_IDS=( "${MISSING_IDS[@]:START_IDX:LEN}" )
echo "[INFO] Task ${TASK_ID}/${N_TASKS} handles missing indices ${START_IDX}..${END_IDX}"
echo "[INFO] OBJ_IDS: ${OBJ_IDS[*]}"

# ================= BUILD TASK JSON =================
TASK_JSON_HOST="${HOST_CACHE_DIR}/tmp_json/task_${TASK_ID}.json"
TASK_JSON_CONTAINER="${CONTAINER_CACHE}/tmp_json/task_${TASK_ID}.json"

{
  printf '{'
  first=1
  for oid in "${OBJ_IDS[@]}"; do
    if (( first )); then first=0; else printf ','; fi
    printf '"%s.obj": 1.0' "${oid}"
  done
  printf '}\n'
} > "${TASK_JSON_HOST}"

echo "[INFO] task-json: ${TASK_JSON_HOST} => $(cat "${TASK_JSON_HOST}")"

# ================= CMD =================
INNER_CMD="cd ${CONTAINER_CODE}/GraspDataGen && \
export HOME=${CONTAINER_CACHE} && \
export XDG_CACHE_HOME=${CONTAINER_CACHE}/xdg_cache && \
export WARP_CACHE_ROOT=${CONTAINER_CACHE}/warp_cache && \
export OMNI_USER_DATA_DIR=${CONTAINER_CACHE}/data && \
export OMNI_CACHE_DIR=${CONTAINER_CACHE}/cache && \
export OMNI_LOGS_DIR=${CONTAINER_CACHE}/logs && \
/isaac-sim/python.sh ${SCRIPT_IN_CONTAINER} \
--gripper_config onrobot_rg6 \
--object_scales_json ${TASK_JSON_CONTAINER} \
--object_root ${CONTAINER_DATA}/rotate/combine \
--num_grasps 2000 \
--max_num_envs 2000 \
--sim_output_folder ${CONTAINER_OUTPUT}/datagen_sim_data \
--guess_output_folder ${CONTAINER_OUTPUT}/grasp_guess_data \
--output_failed_grasp_locations"

# ================= RUN =================
MAX_ATTEMPTS=3
attempt=1
SLEEP_SEC=5

while true; do
  echo "$(date) [info] Task ${TASK_ID} attempt ${attempt} starting... (OBJ_IDS: ${OBJ_IDS[*]})"

  if apptainer exec --nv \
      -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
      -B "${HOST_DATASET_DIR}:${CONTAINER_DATA}" \
      -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
      -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
      "${SIF_IMAGE}" \
      /bin/bash -c "${INNER_CMD}"; then

      echo "$(date) [info] Task ${TASK_ID} SUCCESS."
      break
  else
      status=$?
      echo "$(date) [warn] Task ${TASK_ID} FAILED with code $status"

      if (( attempt >= MAX_ATTEMPTS )); then
        echo "$(date) [error] Task ${TASK_ID} failed after ${MAX_ATTEMPTS} failures."
        exit 1
      fi

      sleep "$SLEEP_SEC"
      attempt=$((attempt+1))
  fi
done

echo "Job finished at $(date)"
