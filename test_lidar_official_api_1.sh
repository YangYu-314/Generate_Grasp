#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="/cluster/home/yangyu1/Isaac/Generate_Grasp"
USD_PATH="/cluster/scratch/yangyu1/dataset_obj/converted/usd/1.usd"
OUTPUT_DIR="${CODE_ROOT}/test_official_lidar/1"
CACHE_ROOT="/cluster/scratch/yangyu1/isaac_cache_official_lidar_test"
KIT_CACHE_DIR="${CACHE_ROOT}/kit"
OV_CACHE_DIR="${CACHE_ROOT}/ov"
HOME_DIR="${CACHE_ROOT}/home"
HOME_CACHE_DIR="${HOME_DIR}/.cache"
HOME_OMNI_DIR="${HOME_DIR}/.nvidia-omniverse"

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${KIT_CACHE_DIR}" "${OV_CACHE_DIR}" "${HOME_CACHE_DIR}" "${HOME_OMNI_DIR}"

apptainer exec \
    --nv \
    --bind /cluster/scratch/yangyu1/dataset_obj/converted/usd:/data/usd:ro \
    --bind "${CODE_ROOT}:/code" \
    --bind "${OUTPUT_DIR}:/output" \
    --bind "${KIT_CACHE_DIR}:/isaac-sim/kit/cache" \
    --bind "${OV_CACHE_DIR}:/root/.cache/ov" \
    --bind "${HOME_DIR}:/home/isaacuser" \
    /cluster/scratch/yangyu1/isaaclab_1.0.sif \
    bash -lc '
        export PYTHONUNBUFFERED=1
        export OMNI_KIT_ACCEPT_EULA=YES
        export HOME=/home/isaacuser
        export XDG_CACHE_HOME=/home/isaacuser/.cache
        cd /code
        /isaac-sim/python.sh -u /code/test_lidar_official_api_1.py \
            --usd /data/usd/1.usd \
            --output-dir /output \
            --frames 50 \
            --warmup 10 \
            --distance 0.6 \
            --config-file OS0_REV7_128ch10hz2048res
    '
