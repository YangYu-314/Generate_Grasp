"""
LiDAR dataset generation for single USD objects.
Simplified, modular structure: initialization → collection → storage → visualization.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import matplotlib

# Ensure project imports work when launched via `isaaclab.sh -p Generator/usd_dataset.py`
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

# Use non-interactive backend for headless export
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ============= Isaac Sim Setup =============
from isaacsim import SimulationApp
import carb

# Initialize Isaac Sim in headless mode
simulation_app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

# Set asset root for containers — only apply when the path actually exists so that
# local (non-container) runs don't break the pre-configured Isaac Sim default.
LOCAL_ASSET_ROOT = os.environ.get("ISAAC_ASSETS_PATH", "/isaacsim_assets/Assets/Isaac/5.1")
if os.path.isdir(LOCAL_ASSET_ROOT):
    simulation_app.set_setting("/persistent/isaac/asset_root/default", LOCAL_ASSET_ROOT)
    simulation_app.set_setting("/persistent/isaac/asset_root/nvidia", LOCAL_ASSET_ROOT)
# RTX LiDAR annotators rely on the GenericModelOutput buffer being available on GPU.
simulation_app.set_setting("/app/sensors/nv/lidar/outputBufferOnGPU", True)

# Import Isaac Sim modules after initialization
import omni  # noqa: E402
import omni.kit.commands  # noqa: E402
from pxr import Sdf, UsdGeom  # noqa: E402

from Generator.utils.sensors_old import SensorBuilder  # noqa: E402


# ============= Stage Initialization =============

def reset_stage(stage) -> None:
    """Remove previous prims and create a clean stage."""
    try:
        import omni.replicator.core as rep
        rep.orchestrator.get_instance().reset()
    except Exception as exc:
        print(f"[Warning] Failed to reset replicator orchestrator: {exc}")

    world = stage.GetPrimAtPath("/World")
    if world.IsValid():
        for child in list(world.GetChildren()):
            stage.RemovePrim(child.GetPath())
    else:
        stage.DefinePrim("/World", "Xform")

    looks = stage.GetPrimAtPath("/Looks")
    if looks.IsValid():
        for child in list(looks.GetChildren()):
            stage.RemovePrim(child.GetPath())
    else:
        stage.DefinePrim("/Looks", "Scope")

    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)


def reference_usd(stage, usd_path: Path) -> str:
    """Reference a USD asset under /World/Assets/object and return its prim path."""
    stage.DefinePrim("/World/Assets", "Xform")
    object_prim = stage.DefinePrim("/World/Assets/object", "Xform")
    omni.kit.commands.execute(
        "AddReferenceCommand",
        prim_path=str(object_prim.GetPath()),
        stage=stage,
        reference=Sdf.Reference(assetPath=str(usd_path)),
    )
    return str(object_prim.GetPath())


def setup_stage(stage, usd_path: Path) -> str:
    """
    Initialize stage: reset, reference USD, return object prim path.
    
    Args:
        stage: USD stage context
        usd_path: Path to USD file to reference
    
    Returns:
        Path to the object prim
    """
    reset_stage(stage)
    obj_path = reference_usd(stage, usd_path)
    return obj_path


# ============= LiDAR Collection =============

def collect_lidar_points(
    stage,
    sensor_builder: SensorBuilder,
    frames: int,
    warmup: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collect LiDAR point cloud over multiple frames.
    
    Args:
        stage: USD stage
        sensor_builder: Configured sensor builder
        frames: Number of frames to collect after warmup
        warmup: Number of warmup frames before collection
    
    Returns:
        Tuple of (points [N,3], intensities [N])
    """
    print("[Debug] Enter collect_lidar_points", flush=True)
    timeline = omni.timeline.get_timeline_interface()
    print("[Debug] About to call timeline.play()", flush=True)
    timeline.play()
    print("[Debug] Returned from timeline.play()", flush=True)
    
    # Warmup frames
    for warmup_idx in range(warmup):
        print(f"[Debug] Warmup {warmup_idx + 1}/{warmup}: before simulation_app.update()", flush=True)
        simulation_app.update()
        print(f"[Debug] Warmup {warmup_idx + 1}/{warmup}: after simulation_app.update()", flush=True)
    
    # Collect frames
    points_list, intensities_list = [], []
    for i in range(frames):
        print(f"[Debug] Frame {i + 1}/{frames}: before simulation_app.update()", flush=True)
        simulation_app.update()
        print(f"[Debug] Frame {i + 1}/{frames}: after simulation_app.update()", flush=True)
        print(f"[Debug] Frame {i + 1}/{frames}: before get_lidar_outputs()", flush=True)
        pts, inten = sensor_builder.get_lidar_outputs(stage, return_metadata=False)
        print(f"[Debug] Frame {i + 1}/{frames}: after get_lidar_outputs()", flush=True)
        if len(pts) > 0:
            points_list.append(pts)
            intensities_list.append(inten)
        print(f"  Frame {i + 1}/{frames}: {len(pts)} points collected")
    
    timeline.stop()
    print("[Debug] Returned from timeline.stop()", flush=True)
    
    # Concatenate all frames
    if not points_list:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    
    all_points = np.concatenate(points_list, axis=0).astype(np.float32)
    all_intensities = np.concatenate(intensities_list, axis=0).astype(np.float32)
    
    return all_points, all_intensities


# ============= Data Storage =============

def save_lidar_npz(
    points: np.ndarray,
    intensity: np.ndarray,
    output_path: Path,
) -> None:
    """
    Save LiDAR points and intensity as NPZ file.
    
    Args:
        points: Point coordinates [N, 3]
        intensity: Intensity values [N]
        output_path: Output file path
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        points=points.astype(np.float32),
        intensities=intensity.astype(np.float32),
    )
    print(f"  Saved NPZ: {output_path}")


def save_lidar_npy(
    points: np.ndarray,
    intensity: np.ndarray,
    output_path: Path,
) -> None:
    """
    Save points as NPY and combined points+intensity as secondary NPY.
    
    Args:
        points: Point coordinates [N, 3]
        intensity: Intensity values [N]
        output_path: Output file path (will save as .npy and _intensity.npy)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, points.astype(np.float32))
    combined = np.concatenate([points, intensity[:, None]], axis=1)
    np.save(output_path.with_name(output_path.stem + "_intensity.npy"), combined.astype(np.float32))
    print(f"  Saved NPY: {output_path}")


def save_debug_stage(stage, output_path: Path) -> None:
    """
    Save a flattened USD snapshot before any sampling starts.

    Args:
        stage: Active USD stage
        output_path: Output USD file path
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    flattened_layer = stage.Flatten()
    flattened_layer.Export(str(output_path))
    print(f"  Saved flattened pre-sampling stage: {output_path}", flush=True)


def save_source_usd(src_usd: Path, output_dir: Path) -> None:
    """
    Copy source USD and sibling OBJ files for provenance.
    
    Args:
        src_usd: Source USD file path
        output_dir: Output directory
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(src_usd, output_dir / src_usd.name)
        print(f"  Copied USD: {src_usd.name}")
    except Exception as exc:
        print(f"  [Warning] Failed to copy USD {src_usd.name}: {exc}")
    
    obj_candidate = src_usd.with_suffix(".obj")
    if obj_candidate.exists():
        try:
            shutil.copy2(obj_candidate, output_dir / obj_candidate.name)
            print(f"  Copied OBJ: {obj_candidate.name}")
        except Exception as exc:
            print(f"  [Warning] Failed to copy OBJ {obj_candidate.name}: {exc}")


# ============= Visualization =============

def visualize_lidar(
    points: np.ndarray,
    intensity: np.ndarray,
    output_path: Path,
) -> None:
    """
    Generate 3D scatter plot visualization of LiDAR points colored by intensity.
    
    Args:
        points: Point coordinates [N, 3]
        intensity: Intensity values [N]
        output_path: Output PNG file path
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if len(points) == 0:
        print(f"  [Warning] No points to visualize")
        return
    
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        points[:, 0], points[:, 1], points[:, 2],
        c=intensity, s=1, cmap="viridis"
    )
    ax.set_title("LiDAR Point Cloud")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.07)
    ax.set_xlim(-0.15, 0.15)
    ax.set_ylim(-0.15, 0.15)
    ax.set_zlim(-0.15, 0.15)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved visualization: {output_path}")


# ============= Main Processing =============

def process_usd_file(
    usd_path: Path,
    output_root: Path,
    config: dict,
) -> bool:
    """
    Process a single USD file: setup → collect → save → visualize.
    
    Args:
        usd_path: Path to USD file
        output_root: Root output directory
        config: Configuration dictionary with keys:
            - frames: int, number of frames to collect
            - warmup: int, number of warmup frames
            - num_lidars: int, number of LiDARs
            - lidar_distance: float, distance of LiDARs from object
            - include_bottom: bool, whether to include bottom LiDAR
            - visualize: bool, whether to save visualization PNG
            - save_debug_stage: bool, whether to export the stage before sampling
            - save_format: str, 'npz' or 'npy'
    
    Returns:
        True if successful, False otherwise
    """
    try:
        print(f"\n[Processing] {usd_path.stem}")
        
        # 1. Initialize stage and USD
        ctx = omni.usd.get_context()
        stage = ctx.get_stage()
        setup_stage(stage, usd_path)
        
        # 2. Prepare output directory early so we can export the stage
        # before any timeline updates or LiDAR collection happen.
        output_dir = output_root / usd_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)

        # 3. Build sensors
        sensor_builder = SensorBuilder(
            num_lidars=config["num_lidars"],
            num_cameras=0,
            distance_lidar=config["lidar_distance"],
            distance_camera=0.5,
            include_bottom_lidar=config.get("include_bottom", True),
        )
        sensor_builder.build_sensors(stage)
        print(f"  Built {config['num_lidars']} LiDARs")

        if config.get("save_debug_stage", False):
            debug_stage_path = output_dir / f"{usd_path.stem}_pre_sampling_stage.usd"
            save_debug_stage(stage, debug_stage_path)
            print("[Debug] Returned from save_debug_stage()", flush=True)

        # 4. Collect LiDAR points
        print("[Debug] About to call collect_lidar_points()", flush=True)
        points, intensities = collect_lidar_points(
            stage,
            sensor_builder,
            frames=config["frames"],
            warmup=config["warmup"],
        )
        print("[Debug] Returned from collect_lidar_points()", flush=True)
        
        if len(points) == 0:
            raise RuntimeError(f"No LiDAR returns for {usd_path}")
        
        print(f"  Collected {len(points)} total points")
        
        # 5. Save LiDAR data
        if config.get("save_format") == "npy":
            save_lidar_npy(points, intensities, output_dir / f"{usd_path.stem}.npy")
        else:  # default: npz
            save_lidar_npz(points, intensities, output_dir / f"{usd_path.stem}.npz")
        
        # 6. Visualize (optional)
        if config.get("visualize", False):
            visualize_lidar(points, intensities, output_dir / f"{usd_path.stem}_viz.png")
        
        # 7. Save source files
        save_source_usd(usd_path, output_dir)
        
        print(f"[Success] {usd_path.stem}")
        return True
        
    except Exception as e:
        print(f"[Error] Failed to process {usd_path.stem}: {e}")
        return False


# ============= CLI & Main =============

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Generate LiDAR datasets for USD assets.")
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--usd", type=Path, help="Path to a single USD file.")
    group.add_argument("--root", type=Path, help="Dataset root directory containing 'usd' folder.")
    
    parser.add_argument(
        "--ids", type=str, nargs="+",
        help="List of object IDs to process (with --root only)."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory (defaults to USD parent directory)."
    )
    parser.add_argument(
        "--frames", type=int, default=50,
        help="Number of frames to collect after warmup."
    )
    parser.add_argument(
        "--warmup", type=int, default=10,
        help="Number of warmup frames before collection."
    )
    parser.add_argument(
        "--lidars", type=int, default=12,
        help="Number of LiDARs to spawn."
    )
    parser.add_argument(
        "--lidar-distance", type=float, default=0.75,
        help="Radius to position LiDARs around object."
    )
    parser.add_argument(
        "--include-bottom", action="store_true", default=True, dest="include_bottom",
        help="Include bottom-facing LiDAR (default: True)."
    )
    parser.add_argument(
        "--no-bottom", action="store_false", dest="include_bottom",
        help="Disable bottom-facing LiDAR."
    )
    parser.add_argument(
        "--visualize", action="store_true",
        help="Save PNG visualizations of point clouds."
    )
    parser.add_argument(
        "--save-debug-stage", action="store_true",
        help="Export a flattened USD stage with the object and LiDAR sensors before collection."
    )
    parser.add_argument(
        "--save-format", type=str, default="npz", choices=["npz", "npy"],
        help="Output format: npz (compressed, recommended) or npy."
    )
    
    return parser.parse_args()


def main():
    """Main entry point: parse arguments and process USD files."""
    args = parse_args()
    
    # Build configuration
    config = {
        "frames": args.frames,
        "warmup": args.warmup,
        "num_lidars": args.lidars,
        "lidar_distance": args.lidar_distance,
        "include_bottom": args.include_bottom,
        "visualize": args.visualize,
        "save_debug_stage": args.save_debug_stage,
        "save_format": args.save_format,
    }
    
    # Gather tasks
    tasks = []
    if args.usd:
        if not args.usd.exists():
            print(f"[Error] File not found: {args.usd}")
            simulation_app.close()
            return
        tasks = [args.usd]
    
    elif args.root and args.ids:
        usd_dir = args.root / "usd"
        for obj_id in args.ids:
            usd_path = usd_dir / f"{obj_id}.usd"
            if usd_path.exists():
                tasks.append(usd_path)
            else:
                print(f"[Warning] USD file not found: {usd_path}")
    
    if not tasks:
        print("[Error] No valid tasks found.")
        simulation_app.close()
        return
    
    # Determine output directory
    base_out_dir = args.output_dir if args.output_dir else tasks[0].parent
    base_out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[Main] Processing {len(tasks)} USD file(s)")
    print(f"[Main] Output directory: {base_out_dir}")
    
    # Process each task
    successful = 0
    for usd_path in tasks:
        if process_usd_file(usd_path, base_out_dir, config):
            successful += 1
    
    print(f"\n[Summary] {successful}/{len(tasks)} files processed successfully")
    simulation_app.close()


if __name__ == "__main__":
    main()
