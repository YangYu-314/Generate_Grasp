#!/usr/bin/env bash

set -e

source /cluster/home/yangyu1/grasp/bin/activate

# Root of this repo
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Paths
CODE_DIR="${REPO_ROOT}/GraspGen"
DATA_ROOT="/cluster/scratch/yangyu1/dataset_merged_full"

# Checkpoints
GEN_CKPT="/cluster/scratch/yangyu1/graspgen_train/graspgen_train_54889318/last.pth"
DIS_CKPT="/cluster/scratch/yangyu1/graspgen_train_dis/graspgen_train_dis_55069016/last.pth"

echo "Running GraspGen inference (physics mode) on index 0"
echo "  Code dir:   ${CODE_DIR}"
echo "  Data root:  ${DATA_ROOT}"
echo "  Gen ckpt:   ${GEN_CKPT}"
echo "  Dis ckpt:   ${DIS_CKPT}"

cd "${CODE_DIR}"

python scripts/infer_object_pc_to_npy.py \
  --mode physics \
  --input_root "${DATA_ROOT}" \
  --start_idx 0 \
  --end_idx 0 \
  --gen_ckpt "${GEN_CKPT}" \
  --dis_ckpt "${DIS_CKPT}" \
  --num_grasps 100 \
  --topk_grasps 50 \
  --overwrite

echo "Done. Check output under: ${DATA_ROOT}/0/*_grasps.npz"

