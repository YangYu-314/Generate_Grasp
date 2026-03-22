#!/usr/bin/env bash

set -euo pipefail

# Batch submit for all 24 model pairs:
#   modes: xyz, intensity, physics
#   datasets: 1..8
#
# Usage:
#   bash batch_submit_infer.sh
#   bash batch_submit_infer.sh 0-100
#
# Arg1:
#   obj_spec, default is 0-99

OBJ_SPEC="${1:-0-99}"

get_gen_id() {
  local mode="$1"
  local idx="$2"
  case "${mode}" in
    xyz)
      case "${idx}" in
        1) echo 57138240 ;; 2) echo 57138241 ;; 3) echo 57138242 ;; 4) echo 57138243 ;;
        5) echo 57138244 ;; 6) echo 57138245 ;; 7) echo 57138246 ;; 8) echo 57138247 ;;
      esac
      ;;
    intensity)
      case "${idx}" in
        1) echo 57138248 ;; 2) echo 57138251 ;; 3) echo 57138252 ;; 4) echo 57138253 ;;
        5) echo 57138254 ;; 6) echo 57138255 ;; 7) echo 57138256 ;; 8) echo 57138257 ;;
      esac
      ;;
    physics)
      case "${idx}" in
        1) echo 57138258 ;; 2) echo 57138259 ;; 3) echo 57138260 ;; 4) echo 57138261 ;;
        5) echo 57138262 ;; 6) echo 57138263 ;; 7) echo 57138264 ;; 8) echo 57138265 ;;
      esac
      ;;
  esac
}

get_dis_id() {
  local mode="$1"
  local idx="$2"
  case "${mode}" in
    xyz)
      case "${idx}" in
        1) echo 57344145 ;; 2) echo 57344156 ;; 3) echo 57344158 ;; 4) echo 57344169 ;;
        5) echo 57344186 ;; 6) echo 57344189 ;; 7) echo 57344201 ;; 8) echo 57344218 ;;
      esac
      ;;
    intensity)
      case "${idx}" in
        1) echo 57344257 ;; 2) echo 57344266 ;; 3) echo 57344276 ;; 4) echo 57344280 ;;
        5) echo 57344283 ;; 6) echo 57344301 ;; 7) echo 57344307 ;; 8) echo 57344314 ;;
      esac
      ;;
    physics)
      case "${idx}" in
        1) echo 57344319 ;; 2) echo 57344337 ;; 3) echo 57344342 ;; 4) echo 57344346 ;;
        5) echo 57344365 ;; 6) echo 57344374 ;; 7) echo 57344411 ;; 8) echo 57344417 ;;
      esac
      ;;
  esac
}

for mode in xyz intensity physics; do
  for dataset_idx in 1 2 3 4 5 6 7 8; do
    gen_id="$(get_gen_id "${mode}" "${dataset_idx}")"
    dis_id="$(get_dis_id "${mode}" "${dataset_idx}")"

    gen_ckpt="graspgen_train/train_gen_${mode}_${dataset_idx}_${gen_id}/last.pth"
    dis_ckpt="graspgen_train_dis/train_dis_${mode}_${dataset_idx}_${dis_id}/last.pth"

    echo "Submitting: dataset=${dataset_idx}, mode=${mode}, obj=${OBJ_SPEC}"
    echo "  gen: ${gen_ckpt}"
    echo "  dis: ${dis_ckpt}"

    sbatch grasp_infer.sh \
      "${dataset_idx}" \
      "${OBJ_SPEC}" \
      "${mode}" \
      "${gen_ckpt}" \
      "${dis_ckpt}"
  done
done

echo "Submitted 24 jobs."
