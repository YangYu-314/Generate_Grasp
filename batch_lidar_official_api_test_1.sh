#!/usr/bin/env bash
#SBATCH --job-name=lidar_api_1
#SBATCH --output=/cluster/home/yangyu1/Isaac/Generate_Grasp/log/test_lidar_official_api_1_%j.out
#SBATCH --error=/cluster/home/yangyu1/Isaac/Generate_Grasp/log/test_lidar_official_api_1_%j.err
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --tmp=20G

set -euo pipefail

/usr/bin/mkdir -p /cluster/home/yangyu1/Isaac/Generate_Grasp/log
/usr/bin/bash /cluster/home/yangyu1/Isaac/Generate_Grasp/test_lidar_official_api_1.sh
