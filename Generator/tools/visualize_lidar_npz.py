#!/usr/bin/env python3
"""Visualize LiDAR point clouds after downsampling and optional interpolation.

Supported NPZ layouts:
1. ``points`` with shape ``(N, 3)`` and ``intensities`` with shape ``(N,)``
2. A single array with shape ``(N, 4)`` where the last channel is intensity
3. A single array with shape ``(N, 3)``; intensity defaults to zeros

By default the script:
- downsamples with voxel aggregation to at most 8192 points
- linearly interpolates local neighbors if the downsampled cloud has fewer points
- visualizes the processed cloud with colors mapped from intensity
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.spatial import cKDTree


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a .npz file, or a directory containing exactly one .npz file.",
    )
    parser.add_argument(
        "--target-points",
        type=int,
        default=8192,
        help="Target number of points after preprocessing.",
    )
    parser.add_argument(
        "--sampler",
        choices=("voxel", "fps"),
        default="voxel",
        help="Downsampling method used before interpolation.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=None,
        help="Use a fixed voxel size instead of auto-searching one for the target count.",
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=8,
        help="Number of local neighbors to sample from when interpolating new points.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for interpolation.",
    )
    parser.add_argument(
        "--backend",
        choices=("meshcat", "matplotlib"),
        default="meshcat",
        help="Visualization backend.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=0.004,
        help="Point size used by the visualization backend.",
    )
    parser.add_argument(
        "--show-original",
        action="store_true",
        help="Also show the raw point cloud.",
    )
    parser.add_argument(
        "--no-vis",
        action="store_true",
        help="Only preprocess and print a summary, without opening an interactive viewer.",
    )
    parser.add_argument(
        "--save-processed",
        type=Path,
        default=None,
        help="Optional path to save the processed cloud as .npy or .npz.",
    )
    parser.add_argument(
        "--save-figure",
        type=Path,
        default=None,
        help="Optional path to save a rendered figure. Supported with matplotlib backend.",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="viridis",
        help="Matplotlib colormap used to render intensity.",
    )
    parser.add_argument(
        "--axis-min",
        type=float,
        default=-0.2,
        help="Lower axis limit used for x/y/z in matplotlib renders.",
    )
    parser.add_argument(
        "--axis-max",
        type=float,
        default=0.2,
        help="Upper axis limit used for x/y/z in matplotlib renders.",
    )
    parser.add_argument(
        "--annotation-root",
        type=Path,
        default=Path("../dataset_partnet"),
        help="Root directory used to load annotation.json for plot titles.",
    )
    return parser.parse_args()


def resolve_input_path(input_path: Path) -> Path:
    if input_path.is_file():
        if input_path.suffix not in {".npz", ".npy"}:
            raise ValueError(f"Expected a .npz or .npy file, got: {input_path}")
        return input_path

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    export_id = infer_export_id(input_path)
    if export_id is not None:
        preferred = [
            input_path / f"{export_id}.npy",
            input_path / f"{export_id}_origin.npz",
            input_path / f"{export_id}.npz",
        ]
        for candidate in preferred:
            if candidate.is_file():
                return candidate

    matches = sorted(list(input_path.rglob("*.npy")) + list(input_path.rglob("*.npz")))
    if not matches:
        raise FileNotFoundError(f"No .npy or .npz file found under: {input_path}")
    if len(matches) > 1:
        raise ValueError(
            f"Found multiple .npy/.npz files under {input_path}, please pass a file directly."
        )
    return matches[0]


def ensure_n_by_c(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {array.shape}")
    if array.shape[1] in (3, 4):
        return array
    if array.shape[0] in (3, 4):
        return array.T
    raise ValueError(f"Unsupported array shape: {array.shape}")


def infer_export_id(npz_path: Path) -> str | None:
    candidates = [npz_path.stem, npz_path.parent.name, npz_path.parent.parent.name]
    for candidate in candidates:
        normalized = candidate.removesuffix("_origin")
        if re.fullmatch(r"\d+", normalized):
            return normalized
    return None


def build_plot_title(npz_path: Path, annotation_root: Path | None) -> str:
    export_id = infer_export_id(npz_path)
    if export_id is None:
        return npz_path.stem

    if annotation_root is None:
        return export_id

    annotation_path = annotation_root / export_id / "annotation.json"
    if not annotation_path.is_file():
        return export_id

    try:
        annotation = json.loads(annotation_path.read_text())
    except Exception:
        return export_id

    category = str(annotation.get("category", "")).strip()
    object_name = str(annotation.get("object_name", "")).strip()
    source_anno_id = str(annotation.get("source_anno_id", "")).strip()

    if category:
        display_name = category
    elif object_name and not object_name.isdigit():
        display_name = object_name
    elif source_anno_id and not source_anno_id.isdigit():
        display_name = source_anno_id
    elif object_name:
        display_name = object_name
    elif source_anno_id:
        display_name = source_anno_id
    else:
        display_name = "Unknown"

    return f"{export_id} | {display_name}"


def load_point_cloud(input_path: Path) -> np.ndarray:
    if input_path.suffix == ".npy":
        array = ensure_n_by_c(np.asarray(np.load(input_path), dtype=np.float32))
        if array.shape[1] == 3:
            intensity = np.zeros(array.shape[0], dtype=np.float32)
            return np.concatenate([array, intensity[:, None]], axis=1)
        return array.astype(np.float32, copy=False)

    with np.load(input_path) as data:
        if "points" in data.files:
            points = ensure_n_by_c(np.asarray(data["points"], dtype=np.float32))
            if points.shape[1] == 4:
                return points.astype(np.float32, copy=False)

            if "intensities" in data.files:
                intensities = np.asarray(data["intensities"], dtype=np.float32)
            else:
                intensities = np.zeros(points.shape[0], dtype=np.float32)

            if intensities.ndim == 2 and 1 in intensities.shape:
                intensities = intensities.reshape(-1)
            if intensities.ndim != 1 or intensities.shape[0] != points.shape[0]:
                raise ValueError(
                    "Expected intensities to have shape (N,) matching points."
                )

            return np.concatenate([points[:, :3], intensities[:, None]], axis=1)

        if len(data.files) != 1:
            raise ValueError(
                f"Unsupported NPZ layout in {input_path}. Keys: {list(data.files)}"
            )

        array = ensure_n_by_c(np.asarray(data[data.files[0]], dtype=np.float32))
        if array.shape[1] == 3:
            intensity = np.zeros(array.shape[0], dtype=np.float32)
            return np.concatenate([array, intensity[:, None]], axis=1)
        return array.astype(np.float32, copy=False)


def voxel_downsample(point_cloud: np.ndarray, voxel_size: float) -> np.ndarray:
    if len(point_cloud) == 0 or voxel_size <= 0:
        return point_cloud.copy()

    xyz = point_cloud[:, :3]
    origin = xyz.min(axis=0, keepdims=True)
    voxel_ids = np.floor((xyz - origin) / voxel_size).astype(np.int64)
    _, inverse = np.unique(voxel_ids, axis=0, return_inverse=True)

    counts = np.bincount(inverse)
    sums = np.zeros((counts.shape[0], point_cloud.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, point_cloud)

    downsampled = sums / counts[:, None]
    return downsampled.astype(np.float32)


def auto_voxel_downsample(
    point_cloud: np.ndarray,
    target_points: int,
    max_iters: int = 24,
) -> Tuple[np.ndarray, float | None]:
    if len(point_cloud) <= target_points:
        return point_cloud.copy(), None

    xyz = point_cloud[:, :3]
    span = np.ptp(xyz, axis=0)
    base_scale = max(float(np.max(span)), float(np.linalg.norm(span)))
    if base_scale <= 0:
        return point_cloud[:target_points].copy(), None

    high = base_scale / max(target_points ** (1.0 / 3.0), 1.0)
    high = max(high, 1e-6)
    candidate = voxel_downsample(point_cloud, high)

    for _ in range(max_iters):
        if len(candidate) <= target_points:
            break
        high *= 2.0
        candidate = voxel_downsample(point_cloud, high)

    low = 0.0
    best = candidate
    for _ in range(max_iters):
        mid = 0.5 * (low + high)
        if mid <= 0:
            break
        candidate = voxel_downsample(point_cloud, mid)
        if len(candidate) <= target_points:
            best = candidate
            high = mid
        else:
            low = mid

    return best, high


def fps_downsample(
    point_cloud: np.ndarray,
    target_points: int,
) -> np.ndarray:
    if len(point_cloud) <= target_points:
        return point_cloud.copy()

    try:
        import torch
        from pointnet2_ops import pointnet2_utils
    except ImportError as exc:
        raise ImportError(
            "FPS requires pointnet2_ops to be installed in the active environment."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("FPS downsampling requires CUDA, but no CUDA device is available.")

    # pointnet2_ops skips points with ||xyz||^2 <= 1e-3 as if they were zero padding.
    # Our clouds are centered near the origin, so apply a constant translation before
    # sampling. Pairwise distances are translation-invariant, so the FPS result is
    # unchanged relative to standard FPS, but the near-origin heuristic is bypassed.
    xyz_np = point_cloud[:, :3].astype(np.float32, copy=False) + np.array(
        [1.0, 0.0, 0.0], dtype=np.float32
    )
    xyz = torch.from_numpy(xyz_np).unsqueeze(0).to(device="cuda", dtype=torch.float32)
    with torch.no_grad():
        idx = pointnet2_utils.furthest_point_sample(xyz, target_points)
    sampled_idx = idx.squeeze(0).cpu().numpy().astype(np.int64, copy=False)
    return point_cloud[sampled_idx].astype(np.float32, copy=False)


def interpolate_to_target(
    point_cloud: np.ndarray,
    target_points: int,
    neighbors: int,
    seed: int,
) -> np.ndarray:
    current_points = len(point_cloud)
    if current_points == 0:
        raise ValueError("Point cloud is empty after downsampling.")
    if current_points >= target_points:
        return point_cloud[:target_points].copy()
    if current_points == 1:
        return np.repeat(point_cloud, target_points, axis=0).astype(np.float32)

    xyz = point_cloud[:, :3]
    tree = cKDTree(xyz)

    k = max(1, min(neighbors, current_points - 1))
    _, indices = tree.query(xyz, k=k + 1)
    if indices.ndim == 1:
        indices = indices[:, None]
    neighbor_indices = indices[:, 1:]

    rng = np.random.default_rng(seed)
    missing = target_points - current_points
    base_indices = rng.integers(0, current_points, size=missing)
    partner_choices = rng.integers(0, neighbor_indices.shape[1], size=missing)
    partner_indices = neighbor_indices[base_indices, partner_choices]
    alpha = rng.random((missing, 1)).astype(np.float32)

    synthesized = (
        point_cloud[base_indices] * (1.0 - alpha)
        + point_cloud[partner_indices] * alpha
    )
    return np.concatenate([point_cloud, synthesized.astype(np.float32)], axis=0)


def intensity_to_rgb(intensity: np.ndarray, cmap_name: str) -> np.ndarray:
    colors, _, _ = intensity_to_rgb_and_scale(intensity, cmap_name)
    return colors


def intensity_to_rgb_and_scale(
    intensity: np.ndarray,
    cmap_name: str,
):
    from matplotlib import colormaps, colors as mpl_colors

    intensity = np.asarray(intensity, dtype=np.float32)
    cmap = colormaps[cmap_name]

    if intensity.size == 0:
        norm = mpl_colors.Normalize(vmin=0.0, vmax=1.0, clip=True)
        return np.zeros((0, 3), dtype=np.float32), norm, cmap

    lo, hi = np.percentile(intensity, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(intensity))
        hi = float(np.max(intensity))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = 0.0, 1.0

    norm = mpl_colors.Normalize(vmin=float(lo), vmax=float(hi), clip=True)
    rgb = np.asarray(cmap(norm(intensity))[:, :3], dtype=np.float32)
    return rgb, norm, cmap


def visualize_meshcat(
    processed: np.ndarray,
    cmap_name: str,
    point_size: float,
    original: np.ndarray | None = None,
) -> None:
    import meshcat
    import meshcat.geometry as geometry

    vis = meshcat.Visualizer()
    vis.delete()

    if original is not None:
        vis["original"].set_object(
            geometry.PointCloud(
                position=original[:, :3].T.astype(np.float32),
                color=intensity_to_rgb(original[:, 3], cmap_name).T,
                size=max(point_size * 0.6, 0.001),
            )
        )

    vis["processed"].set_object(
        geometry.PointCloud(
            position=processed[:, :3].T.astype(np.float32),
            color=intensity_to_rgb(processed[:, 3], cmap_name).T,
            size=point_size,
        )
    )

    url = vis.url()
    print(f"Meshcat URL: {url}")
    print("Objects: /processed" + (" and /original" if original is not None else ""))
    input("Press Enter to close the viewer...\n")


def visualize_matplotlib(
    processed: np.ndarray,
    cmap_name: str,
    point_size: float,
    original: np.ndarray | None = None,
    save_figure: Path | None = None,
    interactive: bool = True,
    axis_min: float = -0.2,
    axis_max: float = 0.2,
    title: str = "LiDAR Point Cloud",
) -> None:
    import matplotlib

    if save_figure is not None or not interactive:
        matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable

    scale_source = processed[:, 3]
    if original is not None:
        scale_source = np.concatenate([original[:, 3], processed[:, 3]], axis=0)

    _, norm, cmap = intensity_to_rgb_and_scale(scale_source, cmap_name)
    processed_colors = np.asarray(cmap(norm(processed[:, 3]))[:, :3], dtype=np.float32)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    if original is not None:
        original_colors = np.asarray(cmap(norm(original[:, 3]))[:, :3], dtype=np.float32)
        ax.scatter(
            original[:, 0],
            original[:, 1],
            original[:, 2],
            c=original_colors,
            s=max(point_size * 200.0, 0.5),
            alpha=0.2,
        )

    ax.scatter(
        processed[:, 0],
        processed[:, 1],
        processed[:, 2],
        c=processed_colors,
        s=max(point_size * 250.0, 1.0),
    )
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.set_zlim(axis_min, axis_max)
    ax.set_box_aspect((1.0, 1.0, 1.0))

    colorbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        fraction=0.03,
        pad=0.06,
    )
    colorbar.set_label("")

    plt.tight_layout()

    if save_figure is not None:
        save_figure.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_figure, dpi=200)
        print(f"Saved figure to: {save_figure}")

    if interactive:
        plt.show()
    else:
        plt.close(fig)


def save_processed_array(output_path: Path, point_cloud: np.ndarray) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".npy":
        np.save(output_path, point_cloud.astype(np.float32))
        return

    if output_path.suffix == ".npz":
        np.savez_compressed(
            output_path,
            points=point_cloud[:, :3].astype(np.float32),
            intensities=point_cloud[:, 3].astype(np.float32),
        )
        return

    raise ValueError(f"Unsupported save format for: {output_path}")


def main() -> int:
    args = parse_args()
    input_path = resolve_input_path(args.input_path)
    raw = load_point_cloud(input_path)

    if raw.shape[1] != 4:
        raise ValueError(f"Expected 4 channels after loading, got {raw.shape}")

    if args.target_points <= 0:
        raise ValueError("--target-points must be positive.")

    if args.voxel_size is not None and args.voxel_size <= 0:
        raise ValueError("--voxel-size must be positive.")

    if args.save_figure is not None and args.backend != "matplotlib":
        raise ValueError("--save-figure currently requires --backend matplotlib.")

    if args.axis_min >= args.axis_max:
        raise ValueError("--axis-min must be smaller than --axis-max.")

    use_existing_processed = (
        input_path.suffix == ".npy"
        and raw.ndim == 2
        and raw.shape[1] == 4
        and raw.shape[0] == args.target_points
    )

    sampler_info = args.sampler

    if use_existing_processed:
        downsampled = raw
        processed = raw.astype(np.float32, copy=False)
        voxel_size = None
        sampler_info = "existing_npy"
    else:
        if args.sampler == "fps":
            if args.voxel_size is not None:
                raise ValueError("--voxel-size is only valid when --sampler voxel.")
            downsampled = fps_downsample(raw, args.target_points)
            voxel_size = None
        else:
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
        )

    print(f"Input file: {input_path}")
    print(f"Sampler: {sampler_info}")
    print(f"Using existing processed NPY: {use_existing_processed}")
    print(f"Raw points: {len(raw)}")
    if args.sampler == "fps" and not use_existing_processed:
        downsample_detail = "fps"
    elif voxel_size is None:
        downsample_detail = "auto-skipped"
    else:
        downsample_detail = f"{voxel_size:.8f}"

    print(f"Downsample detail: {downsample_detail}")
    print(f"After downsample: {len(downsampled)}")
    print(f"After interpolation: {len(processed)}")
    print(
        "Intensity range: "
        f"[{processed[:, 3].min():.6f}, {processed[:, 3].max():.6f}]"
    )

    if args.save_processed is not None:
        save_processed_array(args.save_processed, processed)
        print(f"Saved processed cloud to: {args.save_processed}")

    original = raw if args.show_original else None
    plot_title = build_plot_title(input_path, args.annotation_root)

    if args.backend == "meshcat":
        if args.no_vis:
            return 0
        visualize_meshcat(
            processed=processed,
            cmap_name=args.cmap,
            point_size=args.point_size,
            original=original,
        )
    else:
        if args.no_vis and args.save_figure is None:
            return 0
        visualize_matplotlib(
            processed=processed,
            cmap_name=args.cmap,
            point_size=args.point_size,
            original=original,
            save_figure=args.save_figure,
            interactive=not args.no_vis,
            axis_min=args.axis_min,
            axis_max=args.axis_max,
            title=plot_title,
        )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
