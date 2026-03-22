#!/bin/bash
#SBATCH --job-name=grasp_infer
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=32G
#SBATCH --gpus=1

set -euo pipefail

source /cluster/home/yangyu1/grasp/bin/activate

CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp/GraspGen"
CKPT_BASE_DIR="/cluster/scratch/yangyu1/output"
CANDIDATES_PER_TRY=500
MIN_CANDIDATES_TOTAL=500

# Usage:
#   sbatch submit_vis_object_pc.sh <dataset_idx> <obj_spec> <mode> <gen_ckpt> <dis_ckpt>
# <dataset_idx>:
#   1..8
# <obj_spec> examples:
#   0
#   0,3,8
#   0-10
#   0,3-5,9
# <mode>:
#   xyz | intensity | physics
# <gen_ckpt> and <dis_ckpt> can be:
#   1) relative paths under ${CKPT_BASE_DIR}
#   2) absolute paths
DATASET_IDX="${1:-}"
OBJ_SPEC="${2:-}"
MODE="${3:-}"
GEN_CKPT_IN="${4:-}"
DIS_CKPT_IN="${5:-}"

if [[ -z "${DATASET_IDX}" || -z "${OBJ_SPEC}" || -z "${MODE}" || -z "${GEN_CKPT_IN}" || -z "${DIS_CKPT_IN}" ]]; then
  echo "Error: missing required arguments."
  echo "Usage: sbatch submit_vis_object_pc.sh <dataset_idx> <obj_spec> <mode> <gen_ckpt> <dis_ckpt>"
  exit 1
fi

case "${DATASET_IDX}" in
  1) DATASET_NAME="1_origin_franka_grasp" ;;
  2) DATASET_NAME="2_origin_franka_pregrasp" ;;
  3) DATASET_NAME="3_origin_onrobot_grasp" ;;
  4) DATASET_NAME="4_origin_onrobot_pregrasp" ;;
  5) DATASET_NAME="5_rotate_franka_grasp" ;;
  6) DATASET_NAME="6_rotate_franka_pregrasp" ;;
  7) DATASET_NAME="7_rotate_onrobot_grasp" ;;
  8) DATASET_NAME="8_rotate_onrobot_pregrasp" ;;
  *)
    echo "Error: invalid dataset_idx '${DATASET_IDX}', expected 1..8"
    exit 1
    ;;
esac

case "${MODE}" in
  xyz)
    POINT_SUFFIX="xyz"
    IN_CHANNELS=3
    ;;
  intensity)
    POINT_SUFFIX="intensity"
    IN_CHANNELS=4
    ;;
  physics)
    POINT_SUFFIX="physics"
    IN_CHANNELS=6
    ;;
  *)
    echo "Error: invalid mode '${MODE}', expected one of: xyz, intensity, physics"
    exit 1
    ;;
esac

if [[ "${GEN_CKPT_IN}" = /* ]]; then
  GEN_CKPT="${GEN_CKPT_IN}"
else
  GEN_CKPT="${CKPT_BASE_DIR}/${GEN_CKPT_IN}"
fi

if [[ "${DIS_CKPT_IN}" = /* ]]; then
  DIS_CKPT="${DIS_CKPT_IN}"
else
  DIS_CKPT="${CKPT_BASE_DIR}/${DIS_CKPT_IN}"
fi

mkdir -p log

cd "${CODE_DIR}"

expand_obj_spec() {
  local spec="$1"
  local IFS=','
  local parts part start end i
  read -ra parts <<< "${spec}"
  for part in "${parts[@]}"; do
    if [[ "${part}" =~ ^[0-9]+$ ]]; then
      echo "${part}"
    elif [[ "${part}" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      start="${BASH_REMATCH[1]}"
      end="${BASH_REMATCH[2]}"
      if (( start > end )); then
        echo "Error: invalid range ${part} (start > end)" >&2
        return 1
      fi
      for ((i=start; i<=end; i++)); do
        echo "${i}"
      done
    else
      echo "Error: invalid obj spec token '${part}'" >&2
      return 1
    fi
  done
}

mapfile -t OBJ_IDXS < <(expand_obj_spec "${OBJ_SPEC}")

OUTPUT_DIR="${CKPT_BASE_DIR}/visualization/${DATASET_NAME}_${MODE}"
mkdir -p "${OUTPUT_DIR}"

for OBJ_IDX in "${OBJ_IDXS[@]}"; do
  POINT_CLOUD="/cluster/scratch/yangyu1/Dataset/${DATASET_NAME}/${OBJ_IDX}/${OBJ_IDX}_points_${POINT_SUFFIX}.npy"
  OUTPUT_YAML="${OUTPUT_DIR}/${OBJ_IDX}_grasps.yaml"

  echo "Running vis_object_pc.py"
  echo "  dataset_idx:  ${DATASET_IDX}"
  echo "  dataset_name: ${DATASET_NAME}"
  echo "  obj_idx:      ${OBJ_IDX}"
  echo "  mode:         ${MODE}"
  echo "  in_channels:  ${IN_CHANNELS}"
  echo "  point_cloud:  ${POINT_CLOUD}"
  echo "  generator:    ${GEN_CKPT}"
  echo "  discriminator:${DIS_CKPT}"
  echo "  output_dir:   ${OUTPUT_DIR}"
  echo "  output:       ${OUTPUT_YAML}"

  python scripts/vis_object_pc.py \
    --point-cloud "${POINT_CLOUD}" \
    --generator-ckpt "${GEN_CKPT}" \
    --discriminator-ckpt "${DIS_CKPT}" \
    --gripper-name franka_panda \
    --in-channels "${IN_CHANNELS}" \
    --num-grasps "${CANDIDATES_PER_TRY}" \
    --min-grasps "${MIN_CANDIDATES_TOTAL}" \
    --grasp-threshold -1 \
    --save-topk 100 \
    --output-yaml "${OUTPUT_YAML}"
done

echo "Done."
