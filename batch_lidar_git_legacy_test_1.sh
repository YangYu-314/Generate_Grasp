#!/bin/bash
#SBATCH --job-name=test_lidar_git_legacy_1
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=20G

set -euo pipefail

HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
mkdir -p "${HOST_CODE_DIR}/log"

echo "[Job] $(date) starting git-legacy LiDAR test for 1"
echo "[Job] Running on host: $(hostname)"

bash "${HOST_CODE_DIR}/test_lidar_git_legacy_1.sh"

echo "[Job] $(date) finished git-legacy LiDAR test for 1"
