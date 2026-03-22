#!/bin/bash
#SBATCH --job-name=convert_yaml_json
#SBATCH --output=log/%x_%A_%a.out
#SBATCH --error=log/%x_%A_%a.err
#SBATCH --array=0-99
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G

set -euo pipefail

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
CONVERTER="${HOST_CODE_DIR}/GraspDataGen/scripts/graspgen/tools/convert_yaml_to_json.py"
DATASET_ROOT="/cluster/scratch/yangyu1/Dataset"
LIDAR_DIR="/cluster/scratch/yangyu1/lidar_output_fibonacci"

mkdir -p log

# Define all 8 dataset variants
# Format: dataset_name:yaml_source_dir:use_pregrasp_flag (true/false)
declare -a DATASET_CONFIGS=(
  "1_origin_franka_grasp:/cluster/scratch/yangyu1/grasp_origin_franka/datagen_sim_data/franka_panda:false"
  "2_origin_franka_pregrasp:/cluster/scratch/yangyu1/grasp_origin_franka/datagen_sim_data/franka_panda:true"
  "3_origin_onrobot_grasp:/cluster/scratch/yangyu1/grasp_origin_onrobot/datagen_sim_data/onrobot_rg6:false"
  "4_origin_onrobot_pregrasp:/cluster/scratch/yangyu1/grasp_origin_onrobot/datagen_sim_data/onrobot_rg6:true"
  "5_rotate_franka_grasp:/cluster/scratch/yangyu1/grasp_rotate_franka/datagen_sim_data/franka_panda:false"
  "6_rotate_franka_pregrasp:/cluster/scratch/yangyu1/grasp_rotate_franka/datagen_sim_data/franka_panda:true"
  "7_rotate_onrobot_grasp:/cluster/scratch/yangyu1/grasp_rotate_onrobot/datagen_sim_data/onrobot_rg6:false"
  "8_rotate_onrobot_pregrasp:/cluster/scratch/yangyu1/grasp_rotate_onrobot/datagen_sim_data/onrobot_rg6:true"
)

source ~/trimesh/bin/activate
PYTHON_BIN="python3"

MAX_ID=3040
TOTAL_IDS=$((MAX_ID + 1))

TASK_MIN=${SLURM_ARRAY_TASK_MIN:-0}
TASK_MAX=${SLURM_ARRAY_TASK_MAX:-99}
NTASKS=$((TASK_MAX - TASK_MIN + 1))

IDX=${SLURM_ARRAY_TASK_ID}

CHUNK_SIZE=$(( (TOTAL_IDS + NTASKS - 1) / NTASKS ))
START=$(( (IDX - TASK_MIN) * CHUNK_SIZE ))
END=$(( START + CHUNK_SIZE ))
if (( START >= TOTAL_IDS )); then
  echo "Task ${IDX}: start ${START} >= total ${TOTAL_IDS}, skip."
  exit 0
fi
if (( END > TOTAL_IDS )); then END=${TOTAL_IDS}; fi

echo "Task ${IDX}: processing IDs ${START}..$((END-1)) of ${TOTAL_IDS}"
echo "Dataset configs: ${#DATASET_CONFIGS[@]}"

# Process each dataset variant
for config in "${DATASET_CONFIGS[@]}"; do
  IFS=':' read -r DATASET_NAME YAML_ROOT PREGRASP_FLAG <<< "$config"
  
  DATASET_PATH="${DATASET_ROOT}/${DATASET_NAME}"
  MISSING_LOG="log/missing_${SLURM_JOB_ID}_${IDX}_${DATASET_NAME}.log"
  FAIL_LOG="log/failed_${SLURM_JOB_ID}_${IDX}_${DATASET_NAME}.log"
  
  echo "Processing dataset: ${DATASET_NAME}"
  echo "YAML source: ${YAML_ROOT}"
  echo "Output path: ${DATASET_PATH}"
  echo "Pregrasp flag: ${PREGRASP_FLAG}"
  
  for ((id=START; id<END; id++)); do
    # Create directory structure for this ID
    ID_DIR="${DATASET_PATH}/${id}"
    mkdir -p "${ID_DIR}"
    
    # Paths
    YAML_PATH="${YAML_ROOT}/${id}.yaml"
    JSON_PATH="${ID_DIR}/${id}.json"
    
    # Copy Lidar NPY files from source (3 files per ID)
    for npy_file in "${LIDAR_DIR}/${id}"/*_points_*.npy; do
      if [[ -f "$npy_file" ]]; then
        cp "$npy_file" "${ID_DIR}/"
      fi
    done
    
    # Convert YAML to JSON
    if [[ ! -f "${YAML_PATH}" ]]; then
      echo "Missing YAML: ${YAML_PATH}" >> "${MISSING_LOG}"
      # Create empty JSON file to mark processed
      echo '{"error": "Missing YAML file"}' > "${JSON_PATH}"
      continue
    fi
    
    # Skip if JSON exists and is non-empty (and not error file)
    if [[ -s "${JSON_PATH}" ]] && ! grep -q "error" "${JSON_PATH}" 2>/dev/null; then
      continue
    fi
    
    # Run converter with appropriate flag
    if [[ "${PREGRASP_FLAG}" == "true" ]]; then
      if HOME=/tmp "${PYTHON_BIN}" "${CONVERTER}" "${YAML_PATH}" "${JSON_PATH}" --use-pregrasp; then
        echo "Success: ${YAML_PATH} (pregrasp)"
      else
        echo "Failed: ${YAML_PATH}" >> "${FAIL_LOG}"
      fi
    else
      if HOME=/tmp "${PYTHON_BIN}" "${CONVERTER}" "${YAML_PATH}" "${JSON_PATH}"; then
        echo "Success: ${YAML_PATH} (grasp)"
      else
        echo "Failed: ${YAML_PATH}" >> "${FAIL_LOG}"
      fi
    fi
  done
done

echo "Task ${IDX}: completed all 8 datasets"
