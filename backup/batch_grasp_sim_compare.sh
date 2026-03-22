#!/bin/bash
#SBATCH --job-name=grasp_sim_compare_franka
#SBATCH --output=logs/%x_%A_%a.out 
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --array=0-152
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=1
#SBATCH --tmp=20G

set -eo pipefail

# ================= CONFIG =================
SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
HOST_DATASET_DIR="/cluster/scratch/yangyu1/dataset_obj"
# 输入 grasp guess YAML 的根目录（只读）
HOST_INPUT_DIR="/cluster/scratch/yangyu1/grasp_output_2"
# 输出 grasp_sim_compare 结果的根目录（写入到 test）
HOST_OUTPUT_DIR="/cluster/scratch/yangyu1/grasp_output_test_uniform"
HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_grasp_compare/${SLURM_ARRAY_TASK_ID}"

CONTAINER_CODE="/code"
CONTAINER_DATA="/data"
CONTAINER_INPUT="/input"
CONTAINER_OUTPUT="/output"
CONTAINER_CACHE="/isaac_cache"

SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/grasp_sim_compare.py"

YAML_DIR_HOST="${HOST_INPUT_DIR}/grasp_guess_data/franka_panda"
USD_DIR_HOST="${HOST_DATASET_DIR}/converted/usd"
OUT_YAML_DIR_HOST="${HOST_OUTPUT_DIR}/grasp_sim_compare_franka/franka_panda"

# ================= PREP MISSING / ID LIST =================
if [ ! -d "${YAML_DIR_HOST}" ]; then
  echo "Missing YAML dir: ${YAML_DIR_HOST}" >&2
  exit 1
fi

if [ ! -d "${USD_DIR_HOST}" ]; then
  echo "Missing USD dir: ${USD_DIR_HOST}" >&2
  exit 1
fi

# Build a stable, numeric-sorted list of IDs that have both YAML and USD
mapfile -t ALL_IDS < <(cd "${YAML_DIR_HOST}" && ls *.yaml 2>/dev/null | sed 's/\.yaml$//' | grep -E '^[0-9]+$' | sort -n)

FILTERED_IDS=()
for id in "${ALL_IDS[@]}"; do
  if [ -f "${USD_DIR_HOST}/${id}.usd" ]; then
    FILTERED_IDS+=("${id}")
  else
    echo "[warn] USD missing for id ${id}, skipping" >&2
  fi
done

# Optionally skip IDs whose target output YAML already exists and is non-empty
TODO_IDS=()
for id in "${FILTERED_IDS[@]}"; do
  out_file="${OUT_YAML_DIR_HOST}/franka_.${id}.yaml"
  if [ -s "${out_file}" ]; then
    echo "[info] Output already exists for id ${id}, skipping" >&2
  else
    TODO_IDS+=("${id}")
  fi
done

TOTAL_ITEMS=${#TODO_IDS[@]}
if [ "$TOTAL_ITEMS" -eq 0 ]; then
  echo "No matching (YAML, USD) pairs found; nothing to do." >&2
  exit 0
fi

NUM_TASKS=$((SLURM_ARRAY_TASK_MAX - SLURM_ARRAY_TASK_MIN + 1))
CHUNK_SIZE=$(( (TOTAL_ITEMS + NUM_TASKS - 1) / NUM_TASKS ))

START_INDEX=$(( SLURM_ARRAY_TASK_ID * CHUNK_SIZE ))
END_INDEX=$(( START_INDEX + CHUNK_SIZE - 1 ))
if [ $END_INDEX -ge $TOTAL_ITEMS ]; then
  END_INDEX=$(( TOTAL_ITEMS - 1 ))
fi

if [ $START_INDEX -ge $TOTAL_ITEMS ]; then
  echo "Task ID $SLURM_ARRAY_TASK_ID has no work (start >= total)." 
  exit 0
fi

ID_LIST=""
for (( i=START_INDEX; i<=END_INDEX; i++ )); do
  ID_LIST+=" ${TODO_IDS[$i]}"
done

echo "Job Array ID: ${SLURM_ARRAY_TASK_ID}"
echo "Processing indices: ${START_INDEX} to ${END_INDEX} / ${TOTAL_ITEMS}"
echo "Object IDs:${ID_LIST}"
echo "Cache dir: ${HOST_CACHE_DIR}"

# ================= MKDIR =================
mkdir -p "${HOST_CACHE_DIR}"
mkdir -p logs
mkdir -p "${HOST_CACHE_DIR}/warp_cache"
mkdir -p "${HOST_CACHE_DIR}/xdg_cache"
mkdir -p "${HOST_OUTPUT_DIR}"

# ================= INNER SCRIPT (executed inside container) =================
INNER_SCRIPT_HOST="${HOST_CACHE_DIR}/run_grasp_sim_compare.sh"
cat > "${INNER_SCRIPT_HOST}" << EOF
#!/bin/bash
set -eo pipefail

cd ${CONTAINER_CODE}/GraspDataGen

export HOME=${CONTAINER_CACHE}
export XDG_CACHE_HOME=${CONTAINER_CACHE}/xdg_cache
export WARP_CACHE_ROOT=${CONTAINER_CACHE}/warp_cache
export OMNI_USER_DATA_DIR=${CONTAINER_CACHE}/data
export OMNI_CACHE_DIR=${CONTAINER_CACHE}/cache
export OMNI_LOGS_DIR=${CONTAINER_CACHE}/logs

mkdir -p ${CONTAINER_OUTPUT}/grasp_sim_compare_franka

for OBJ_ID in ${ID_LIST}; do
  echo "[info] Validating franka grasps for object \${OBJ_ID}"
  /isaac-sim/python.sh ${SCRIPT_IN_CONTAINER} \
    --grasp_file ${CONTAINER_INPUT}/grasp_guess_data/franka_panda/\${OBJ_ID}.yaml \
    --object_usd ${CONTAINER_DATA}/converted/usd/\${OBJ_ID}.usd \
    --save_to_folder ${CONTAINER_OUTPUT}/grasp_sim_compare_franka \
    --file_name_prefix franka_ || echo "[warn] Validation failed for object \${OBJ_ID}"
done
EOF
chmod +x "${INNER_SCRIPT_HOST}"

# ================= RUN =================
MAX_ATTEMPTS=3
attempt=1
SLEEP_SEC=5

while true; do
  echo "$(date) [info] Compare chunk attempt ${attempt} starting..."

  if apptainer exec --nv \
      -B "${HOST_CODE_DIR}:${CONTAINER_CODE}" \
      -B "${HOST_DATASET_DIR}:${CONTAINER_DATA}" \
      -B "${HOST_INPUT_DIR}:${CONTAINER_INPUT}" \
      -B "${HOST_OUTPUT_DIR}:${CONTAINER_OUTPUT}" \
      -B "${HOST_CACHE_DIR}:${CONTAINER_CACHE}" \
      "${SIF_IMAGE}" \
      /bin/bash "${CONTAINER_CACHE}/run_grasp_sim_compare.sh"; then
      echo "$(date) [info] Compare chunk attempt ${attempt} SUCCESS."
      break
  else
      status=$?
      echo "$(date) [warn] Compare chunk attempt ${attempt} FAILED with code $status"
      if (( attempt >= MAX_ATTEMPTS )); then
        echo "$(date) [error] Skipped compare chunk after ${MAX_ATTEMPTS} failures."
        exit 1
      fi
      sleep "$SLEEP_SEC"
      attempt=$((attempt+1))
  fi

done

echo "Job finished at $(date)"
