#!/bin/bash
set -euo pipefail

INPUT_ROOT="../lidar_output_dataset_usd"
PARALLEL=4
PYTHON_BIN="/scratch2/yangyu/env_isaaclab/bin/python"
SCRIPT="Generator/tools/visualize_lidar_npz.py"
TARGET_POINTS=8192
OVERWRITE=0
LIMIT=0

usage() {
    cat <<USAGE
Usage: $0 [options]

Options:
  --input-root PATH         Root directory containing sample folders.
  --parallel N              Parallel workers. Default: 4.
  --python-bin PATH         Python executable. Default: ${PYTHON_BIN}
  --script PATH             Python script. Default: ${SCRIPT}
  --target-points N         Target point count. Default: 8192.
  --overwrite               Overwrite existing {idx}.npy and {idx}.png outputs.
  --limit N                 Only process the first N sample directories.
  -h, --help                Show this help.

Behavior:
  - renames {idx}.npz -> {idx}_origin.npz when needed
  - if a non-empty {idx}.npy already exists and has shape (target_points, 4), reuse it directly for visualization
  - otherwise writes downsampled float32 Nx4 arrays to {idx}.npy in the same directory
  - writes visualization figures to {idx}.png in the same directory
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
        --script)
            SCRIPT="$2"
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

export INPUT_ROOT PYTHON_BIN SCRIPT TARGET_POINTS OVERWRITE

npy_is_valid() {
    "$PYTHON_BIN" - "$1" "$TARGET_POINTS" <<'PY'
import sys
import numpy as np

path = sys.argv[1]
target = int(sys.argv[2])

try:
    arr = np.load(path, mmap_mode="r")
except Exception:
    raise SystemExit(1)

if arr.ndim != 2:
    raise SystemExit(1)
if arr.shape != (target, 4):
    raise SystemExit(1)
raise SystemExit(0)
PY
}

run_one() {
    local sample_dir="$1"
    local export_id raw_npz origin_npz output_npy output_png
    local use_existing_npy npy_valid need_npy need_png
    local -a cmd

    export_id="$(basename "$sample_dir")"
    raw_npz="$sample_dir/${export_id}.npz"
    origin_npz="$sample_dir/${export_id}_origin.npz"
    output_npy="$sample_dir/${export_id}.npy"
    output_png="$sample_dir/${export_id}.png"

    if [[ -f "$raw_npz" && ! -f "$origin_npz" ]]; then
        mv "$raw_npz" "$origin_npz"
    fi

    use_existing_npy=0
    npy_valid=0
    if [[ "$OVERWRITE" -ne 1 && -s "$output_npy" ]] && npy_is_valid "$output_npy"; then
        use_existing_npy=1
        npy_valid=1
    fi

    need_npy=0
    need_png=0

    if [[ "$use_existing_npy" -eq 0 && ( "$OVERWRITE" -eq 1 || "$npy_valid" -eq 0 ) ]]; then
        need_npy=1
    fi

    if [[ "$OVERWRITE" -eq 1 || ! -f "$output_png" ]]; then
        need_png=1
    fi

    if [[ "$use_existing_npy" -eq 0 && ! -f "$origin_npz" ]]; then
        echo "[Skip] ${sample_dir#${INPUT_ROOT}/} (missing ${export_id}_origin.npz and no valid ${export_id}.npy)"
        return 0
    fi

    if [[ "$need_npy" -eq 0 && "$need_png" -eq 0 ]]; then
        echo "[Skip] ${sample_dir#${INPUT_ROOT}/}"
        return 0
    fi

    cmd=(
        "$PYTHON_BIN"
        "$SCRIPT"
    )

    if [[ "$use_existing_npy" -eq 1 ]]; then
        cmd+=("$output_npy")
    else
        cmd+=("$origin_npz")
    fi

    cmd+=(
        --no-vis
        --backend matplotlib
        --target-points "$TARGET_POINTS"
    )

    if [[ "$need_npy" -eq 1 ]]; then
        cmd+=(--save-processed "$output_npy")
    fi

    if [[ "$need_png" -eq 1 ]]; then
        cmd+=(--save-figure "$output_png")
    fi

    echo "[Run] ${sample_dir#${INPUT_ROOT}/}"
    "${cmd[@]}"
}

export -f npy_is_valid
export -f run_one

TMP_LIST="$(mktemp /tmp/lidar_npz_batch.XXXXXX)"
trap 'rm -f "$TMP_LIST"' EXIT

find "$INPUT_ROOT" -type f \( -name '*_origin.npz' -o -name '[0-9][0-9][0-9][0-9].npz' -o -name '[0-9][0-9][0-9][0-9].npy' \) | xargs -I{} dirname {} | sort -u > "$TMP_LIST"

if [[ "$LIMIT" -gt 0 ]]; then
    head -n "$LIMIT" "$TMP_LIST" > "${TMP_LIST}.limited"
    mv "${TMP_LIST}.limited" "$TMP_LIST"
fi

TOTAL="$(wc -l < "$TMP_LIST")"
echo "[BatchDownsample] input_root=${INPUT_ROOT}"
echo "[BatchDownsample] total_samples=${TOTAL} parallel=${PARALLEL} target_points=${TARGET_POINTS}"

if [[ "$TOTAL" -eq 0 ]]; then
    echo "No sample directories with NPZ/NPY files found under ${INPUT_ROOT}" >&2
    exit 1
fi

xargs -a "$TMP_LIST" -I{} -P "$PARALLEL" bash -c 'run_one "$1"' _ {}

echo "[BatchDownsample] done"
