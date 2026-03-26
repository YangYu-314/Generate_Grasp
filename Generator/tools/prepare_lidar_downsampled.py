#!/usr/bin/env python3
"""Rename LiDAR NPZ files to *_origin.npz and save downsampled Nx4 arrays as .npy.

The script operates in-place inside each sample directory:
- {idx}.npz         -> {idx}_origin.npz
- writes {idx}.npy  as float32 with shape (target_points, 4)

The first three channels are xyz and the fourth channel is intensity.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from visualize_lidar_npz import (
    auto_voxel_downsample,
    infer_export_id,
    interpolate_to_target,
    load_point_cloud,
    voxel_downsample,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a sample directory, a raw .npz file, or an _origin.npz file.",
    )
    parser.add_argument(
        "--target-points",
        type=int,
        default=8192,
        help="Target number of points after preprocessing.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=None,
        help="Optional fixed voxel size. If omitted, voxel size is searched automatically.",
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=8,
        help="Neighbor count used when interpolating points back up to the target size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for interpolation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing {idx}.npy file.",
    )
    return parser.parse_args()


def resolve_sample_dir(input_path: Path) -> Path:
    if input_path.is_dir():
        return input_path
    if input_path.is_file():
        return input_path.parent
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def resolve_export_id(sample_dir: Path) -> str:
    export_id = infer_export_id(sample_dir)
    if export_id is None:
        export_id = infer_export_id(sample_dir / sample_dir.name)
    if export_id is None:
        raise ValueError(f"Could not infer export id from: {sample_dir}")
    return export_id


def resolve_source_npz(sample_dir: Path, export_id: str) -> Path:
    origin_npz = sample_dir / f"{export_id}_origin.npz"
    raw_npz = sample_dir / f"{export_id}.npz"

    if origin_npz.is_file():
        return origin_npz
    if raw_npz.is_file():
        return raw_npz

    matches = sorted(sample_dir.glob("*.npz"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Could not find a unique source NPZ in: {sample_dir}")


def ensure_origin_name(source_npz: Path, export_id: str) -> tuple[Path, bool]:
    origin_npz = source_npz.with_name(f"{export_id}_origin.npz")
    if source_npz.name == origin_npz.name:
        return source_npz, False

    if origin_npz.exists():
        return origin_npz, False

    source_npz.rename(origin_npz)
    return origin_npz, True


def main() -> int:
    args = parse_args()

    if args.target_points <= 0:
        raise ValueError("--target-points must be positive.")
    if args.voxel_size is not None and args.voxel_size <= 0:
        raise ValueError("--voxel-size must be positive.")

    sample_dir = resolve_sample_dir(args.input_path)
    export_id = resolve_export_id(sample_dir)
    source_npz = resolve_source_npz(sample_dir, export_id)
    origin_npz, renamed = ensure_origin_name(source_npz, export_id)
    output_npy = sample_dir / f"{export_id}.npy"

    if output_npy.exists() and not args.overwrite:
        print(f"Sample dir: {sample_dir}")
        print(f"Source NPZ: {origin_npz}")
        print(f"Renamed raw NPZ: {renamed}")
        print(f"Skip existing output: {output_npy}")
        return 0

    raw = load_point_cloud(origin_npz)
    if raw.shape[1] != 4:
        raise ValueError(f"Expected Nx4 point cloud after loading, got {raw.shape}")

    if args.voxel_size is None:
        downsampled, voxel_size = auto_voxel_downsample(raw, args.target_points)
    else:
        voxel_size = args.voxel_size
        downsampled = voxel_downsample(raw, voxel_size)

    processed = interpolate_to_target(
        downsampled,
        target_points=args.target_points,
        neighbors=args.neighbors,
        seed=args.seed,
    ).astype(np.float32)

    np.save(output_npy, processed)

    print(f"Sample dir: {sample_dir}")
    print(f"Source NPZ: {origin_npz}")
    print(f"Renamed raw NPZ: {renamed}")
    print(f"Output NPY: {output_npy}")
    print(f"Raw points: {len(raw)}")
    print("Voxel size: " + ("auto-skipped" if voxel_size is None else f"{voxel_size:.8f}"))
    print(f"After voxel downsample: {len(downsampled)}")
    print(f"Final shape: {processed.shape}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
