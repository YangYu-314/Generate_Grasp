#!/bin/bash
set -euo pipefail

INPUT_ROOT="../lidar_output_dataset_usd"
PARALLEL=4
PYTHON_BIN="/scratch2/yangyu/env_isaaclab/bin/python"
PREP_SCRIPT="Generator/tools/prepare_lidar_downsampled.py"
TARGET_POINTS=8192
OVERWRITE=0
LIMIT=0

usage() {
    cat <<USAGE
Usage: $0 [options]

Options:
  --input-root PATH         Root directory containing LiDAR sample folders.
  --parallel N              Parallel workers. Default: 4.
  --python-bin PATH         Python executable. Default: ${PYTHON_BIN}
  --prep-script PATH        Conversion script. Default: ${PREP_SCRIPT}
  --target-points N         Target point count. Default: 8192.
  --overwrite               Overwrite existing {idx}.npy outputs.
  --limit N                 Only process the first N sample directories.
  -h, --help                Show this help.

Behavior:
  - renames {idx}.npz to {idx}_origin.npz when needed
  - writes downsampled float32 Nx4 arrays to {idx}.npy in the same directory
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-root)
            INPUT_ROOT="$2"
            shift 2
            ;;
        --parallel)
            PARALLEL="$2"
            shift 2
            ;;
        --python-bin)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --prep-script)
            PREP_SCRIPT="$2"
            shift 2
            ;;
        --target-points)
            TARGET_POINTS="$2"
            shift 2
            ;;
        --overwrite)
            OVERWRITE=1
            shift
            ;;
        --limit)
            LIMIT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ ! -d "$INPUT_ROOT" ]]; then
    echo "Input root does not exist: $INPUT_ROOT" >&2
    exit 1
fi

if [[ "$PARALLEL" -le 0 ]]; then
    echo "--parallel must be positive." >&2
    exit 1
fi

if [[ "$TARGET_POINTS" -le 0 ]]; then
    echo "--target-points must be positive." >&2
    exit 1
fi

export INPUT_ROOT PYTHON_BIN PREP_SCRIPT TARGET_POINTS OVERWRITE

run_one() {
    local sample_dir="$1"
    local -a cmd

    cmd=(
        "$PYTHON_BIN"
        "$PREP_SCRIPT"
        "$sample_dir"
        --target-points "$TARGET_POINTS"
    )

    if [[ "$OVERWRITE" -eq 1 ]]; then
        cmd+=(--overwrite)
    fi

    echo "[Run] ${sample_dir#${INPUT_ROOT}/}"
    "${cmd[@]}"
}

export -f run_one

TMP_LIST="$(mktemp /tmp/lidar_prepare_batch.XXXXXX)"
trap 'rm -f "$TMP_LIST"' EXIT

find "$INPUT_ROOT" -type f \( -name '*.npz' \) | xargs -I{} dirname {} | sort -u > "$TMP_LIST"

if [[ "$LIMIT" -gt 0 ]]; then
    head -n "$LIMIT" "$TMP_LIST" > "${TMP_LIST}.limited"
    mv "${TMP_LIST}.limited" "$TMP_LIST"
fi

TOTAL="$(wc -l < "$TMP_LIST")"
echo "[BatchPrep] input_root=${INPUT_ROOT}"
echo "[BatchPrep] total_samples=${TOTAL} parallel=${PARALLEL} target_points=${TARGET_POINTS}"

if [[ "$TOTAL" -eq 0 ]]; then
    echo "No sample directories with NPZ files found under ${INPUT_ROOT}" >&2
    exit 1
fi

xargs -a "$TMP_LIST" -I{} -P "$PARALLEL" bash -c 'run_one "$1"' _ {}

echo "[BatchPrep] done"
