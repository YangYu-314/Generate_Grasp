  #!/bin/bash
  #SBATCH --job-name=generate_grasp_missing_origin_onrobot
  #SBATCH --output=log/%x_%A_%a.out
  #SBATCH --error=log/%x_%A_%a.err
  #SBATCH --array=0-30
  #SBATCH --time=01:00:00
  #SBATCH --ntasks=1
  #SBATCH --cpus-per-task=4
  #SBATCH --mem-per-cpu=16G
  #SBATCH --gpus=1
  #SBATCH --tmp=20G

  set -euo pipefail

  # ================= MISSING ID LIST =================
  MISSING_IDS=(
    104 201 340 472 473 474 505 636 637 638 689 731
    827 828 829 830 831 832 833 834
    903 946
    1152 1153 1154 1155
    1322
    1421 1422 1423 1424
    1430 1431 1432
    1436
    1464
    1576
    1833 1840
    2006 2058 2121
    2179
    2317 2344 2350 2363
    2523
    2683
    2734 2735
    2894
    2917
    2991 2992 2993
    3010
  )

  TOTAL=${#MISSING_IDS[@]}
  N_TASKS=57
  TASK_ID="${SLURM_ARRAY_TASK_ID}"

  PER_TASK=$(( (TOTAL + N_TASKS - 1) / N_TASKS ))

  # ================= CONFIG =================
  SIF_IMAGE="/cluster/scratch/yangyu1/isaaclab_1.0.sif"

  HOST_CODE_DIR="/cluster/home/yangyu1/Isaac/Generate_Grasp"
  HOST_DATASET_DIR="/cluster/scratch/yangyu1/dataset_obj"
  HOST_OUTPUT_DIR="/cluster/scratch/yangyu1/grasp_origin_onrobot"
  HOST_CACHE_DIR="/cluster/scratch/yangyu1/.cache_grasp_missing/${SLURM_ARRAY_TASK_ID}"

  CONTAINER_CODE="/code"
  CONTAINER_DATA="/data"
  CONTAINER_OUTPUT="/output"
  CONTAINER_CACHE="/isaac_cache"

  SCRIPT_IN_CONTAINER="${CONTAINER_CODE}/GraspDataGen/scripts/graspgen/datagen.py"

  # ================= MKDIR =================
  mkdir -p "${HOST_OUTPUT_DIR}"
  mkdir -p "${HOST_CACHE_DIR}"
  mkdir -p logs

  mkdir -p "${HOST_CACHE_DIR}/warp_cache"
  mkdir -p "${HOST_CACHE_DIR}/xdg_cache"
  mkdir -p "${HOST_CACHE_DIR}/kit-data"
  mkdir -p "${HOST_CACHE_DIR}/tmp_json"
  
mkdir -p "${HOST_CACHE_DIR}/user" \
         "${HOST_CACHE_DIR}/data" \
         "${HOST_CACHE_DIR}/cache" \
         "${HOST_CACHE_DIR}/logs" \
         "${HOST_CACHE_DIR}/server" \
         "${HOST_CACHE_DIR}/documents" \
         "${HOST_CACHE_DIR}/warp_cache" \
         "${HOST_CACHE_DIR}/xdg_cache"

  # ================= BUILD TASK JSON (NO PYTHON) ================= 
  START=$(( TASK_ID * PER_TASK ))
  END=$(( START + PER_TASK - 1 ))
  if (( START >= TOTAL )); then
    echo "[SKIP] Task ${TASK_ID}: START=${START} >= TOTAL=${TOTAL}"
    exit 0
  fi
  if (( END >= TOTAL )); then END=$(( TOTAL - 1 )); fi

  # 本 task 要跑的 ID 列表
  OBJ_IDS=( "${MISSING_IDS[@]:START:END-START+1}" )

  echo "[INFO] Task ${TASK_ID}/${N_TASKS} handles indices ${START}..${END} (TOTAL=${TOTAL}, PER_TASK=${PER_TASK})"
  echo "[INFO] OBJ_IDS: ${OBJ_IDS[*]}"

  # 生成一个 JSON：{"13.obj":1.0,"38.obj":1.0,...}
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

  echo "[info] task-json: ${TASK_JSON_HOST} => $(cat "${TASK_JSON_HOST}")"

  # ================= CMD =================
  INNER_CMD="cd ${CONTAINER_CODE}/GraspDataGen && \
  export HOME=${CONTAINER_CACHE} && \
  export XDG_CACHE_HOME=${CONTAINER_CACHE}/xdg_cache && \
  export WARP_CACHE_ROOT=${CONTAINER_CACHE}/warp_cache && \
  export OMNI_USER_DATA_DIR=${CONTAINER_CACHE}/data && \
  export OMNI_CACHE_DIR=${CONTAINER_CACHE}/cache && \
  export OMNI_LOGS_DIR=${CONTAINER_CACHE}/logs && \
  /isaac-sim/python.sh ${SCRIPT_IN_CONTAINER} \
  --gripper_config franka_panda \
  --object_scales_json ${TASK_JSON_CONTAINER} \
  --object_root ${CONTAINER_DATA}/converted/combine \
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
        -B "${HOST_CACHE_DIR}/kit-data:/isaac-sim/kit/data" \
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
