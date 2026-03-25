"""
LiDAR dataset generation for single USD objects.
Simplified, modular structure: initialization → collection → storage → visualization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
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

# Set asset root for containers
LOCAL_ASSET_ROOT = "/isaacsim_assets/Assets/Isaac/5.1"
simulation_app.set_setting("/persistent/isaac/asset_root/default", LOCAL_ASSET_ROOT)
simulation_app.set_setting("/persistent/isaac/asset_root/nvidia", LOCAL_ASSET_ROOT)

# Import Isaac Sim modules after initialization
import omni  # noqa: E402
import omni.kit.commands  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

from Generator.utils.sensors import SensorBuilder  # noqa: E402


# ============= Stage Initialization =============

def init_stage(stage) -> None:
    """Ensure basic stage structure (World and Looks prims)."""
    # Each process gets a fresh Isaac Sim instance with a clean stage, so only ensure prims exist.
    if not stage.GetPrimAtPath("/World").IsValid():
        stage.DefinePrim("/World", "Xform")
    if not stage.GetPrimAtPath("/Looks").IsValid():
        stage.DefinePrim("/Looks", "Scope")
    
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    setup_lighting(stage)


def _set_rotate_xyz(prim, rotation_xyz):
    xform = UsdGeom.Xformable(prim)
    existing_ops = xform.GetOrderedXformOps()
    for op in existing_ops:
        if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
            op.Set(rotation_xyz)
            return
    xform.AddRotateXYZOp().Set(rotation_xyz)


def setup_lighting(stage) -> None:
    """Create a restrained product-shot lighting rig for RGB renders."""
    if not stage.GetPrimAtPath("/World/Lights").IsValid():
        stage.DefinePrim("/World/Lights", "Xform")

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/DomeLight")
    dome.CreateIntensityAttr(90.0)
    dome.CreateColorAttr(Gf.Vec3f(0.96, 0.97, 1.0))

    key = UsdLux.DistantLight.Define(stage, "/World/Lights/KeyLight")
    key.CreateIntensityAttr(1400.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.92))
    key.CreateAngleAttr(1.4)
    _set_rotate_xyz(key.GetPrim(), Gf.Vec3f(52.0, 0.0, 28.0))

    fill = UsdLux.DistantLight.Define(stage, "/World/Lights/FillLight")
    fill.CreateIntensityAttr(260.0)
    fill.CreateColorAttr(Gf.Vec3f(0.9, 0.94, 1.0))
    fill.CreateAngleAttr(4.0)
    _set_rotate_xyz(fill.GetPrim(), Gf.Vec3f(32.0, 0.0, -118.0))

    rim_path = "/World/Lights/RimLight"
    if stage.GetPrimAtPath(rim_path).IsValid():
        stage.RemovePrim(rim_path)


def add_ground_plane(stage, z_height: float = -0.3, half_extent: float = 40.0) -> str:
    """Add a large visual ground plane with a wood MDL material."""
    stage.DefinePrim("/World/Ground", "Xform")
    plane_path = "/World/Ground/WoodPlane"
    plane = UsdGeom.Mesh.Define(stage, plane_path)
    plane.CreatePointsAttr(
        [
            (-half_extent, -half_extent, z_height),
            (half_extent, -half_extent, z_height),
            (half_extent, half_extent, z_height),
            (-half_extent, half_extent, z_height),
        ]
    )
    plane.CreateFaceVertexCountsAttr([3, 3])
    plane.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    plane.CreateSubdivisionSchemeAttr("none")
    plane.GetPrim().CreateAttribute("doubleSided", Sdf.ValueTypeNames.Bool).Set(True)

    primvars_api = UsdGeom.PrimvarsAPI(plane)
    st = primvars_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
    st.Set(
        [
            Gf.Vec2f(0.0, 0.0),
            Gf.Vec2f(20.0, 0.0),
            Gf.Vec2f(20.0, 20.0),
            Gf.Vec2f(0.0, 20.0),
        ]
    )

    material_path = "/Looks/WoodGround"
    material = UsdShade.Material.Define(stage, material_path)

    mdl_shader = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
    mdl_shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    mdl_shader.SetSourceAsset("/material/Wood/Oak.mdl", "mdl")
    mdl_shader.SetSourceAssetSubIdentifier("Oak", "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(mdl_shader.ConnectableAPI(), "out")
    material.CreateDisplacementOutput("mdl").ConnectToSource(mdl_shader.ConnectableAPI(), "out")
    material.CreateVolumeOutput("mdl").ConnectToSource(mdl_shader.ConnectableAPI(), "out")

    preview = UsdShade.Shader.Define(stage, f"{material_path}/PreviewSurface")
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.46, 0.33, 0.21))
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")

    UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(material)
    return plane_path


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


def setup_stage(stage, usd_path: Path, add_ground: bool = False) -> str:
    """
    Initialize stage and reference USD file.
    
    Args:
        stage: USD stage context
        usd_path: Path to USD file to reference
    
    Returns:
        Path to the object prim
    """
    init_stage(stage)
    if add_ground:
        add_ground_plane(stage)
    obj_path = reference_usd(stage, usd_path)
    return obj_path


def _safe_attr_value(prim, attr_name: str):
    attr = prim.GetAttribute(attr_name)
    if not attr or not attr.IsValid():
        return None
    try:
        return attr.Get()
    except Exception:
        return None


def _safe_source_asset(shader: UsdShade.Shader, source_type: str):
    try:
        asset = shader.GetSourceAsset(source_type)
        return asset if asset else None
    except Exception:
        return None


def _safe_source_subidentifier(shader: UsdShade.Shader, source_type: str):
    try:
        sub_id = shader.GetSourceAssetSubIdentifier(source_type)
        return sub_id if sub_id else None
    except Exception:
        return None


def diagnose_material_bindings(stage, object_path: str) -> None:
    """Print runtime material bindings for all meshes under the referenced object."""
    object_prim = stage.GetPrimAtPath(object_path)
    if not object_prim.IsValid():
        print(f"[MaterialDiag] Object prim not found: {object_path}", flush=True)
        return

    looks_prim = stage.GetPrimAtPath(f"{object_path}/Looks")
    physics_prim = stage.GetPrimAtPath(f"{object_path}/Physics")
    print(f"[MaterialDiag] Object prim: {object_path}", flush=True)
    print(f"[MaterialDiag] Looks prim valid: {looks_prim.IsValid()}", flush=True)
    print(f"[MaterialDiag] Physics prim valid: {physics_prim.IsValid()}", flush=True)

    mesh_count = 0
    bound_count = 0
    for prim in Usd.PrimRange(object_prim):
        if not prim.IsA(UsdGeom.Mesh):
            continue

        mesh_count += 1
        mesh_path = str(prim.GetPath())
        binding_api = UsdShade.MaterialBindingAPI(prim)
        material, _ = binding_api.ComputeBoundMaterial()

        if not material or not material.GetPrim().IsValid():
            print(f"[MaterialDiag] Mesh {mesh_path}: NO_BOUND_MATERIAL", flush=True)
            continue

        bound_count += 1
        material_prim = material.GetPrim()
        material_path = str(material_prim.GetPath())
        outputs = []
        for output in material.GetOutputs():
            try:
                attr_name = output.GetAttr().GetName()
            except Exception:
                attr_name = output.GetBaseName()
            outputs.append(attr_name)

        print(
            f"[MaterialDiag] Mesh {mesh_path}: material={material_path} outputs={outputs}",
            flush=True,
        )

        shader_prims = []
        for child in material_prim.GetChildren():
            if child.GetTypeName() == "Shader":
                shader_prims.append(child)
        for shader_prim in shader_prims:
            shader_path = str(shader_prim.GetPath())
            shader = UsdShade.Shader(shader_prim)
            shader_id = _safe_attr_value(shader_prim, "info:id")
            implementation = _safe_attr_value(shader_prim, "info:implementationSource")
            mdl_asset = (
                _safe_source_asset(shader, "mdl")
                or _safe_attr_value(shader_prim, "info:mdl:sourceAsset")
                or _safe_attr_value(shader_prim, "inputs:mdl:sourceAsset")
            )
            mdl_subid = (
                _safe_source_subidentifier(shader, "mdl")
                or _safe_attr_value(shader_prim, "info:mdl:sourceAsset:subIdentifier")
                or _safe_attr_value(shader_prim, "inputs:mdl:sourceAsset:subIdentifier")
            )
            diffuse = _safe_attr_value(shader_prim, "inputs:diffuseColor")
            print(
                "[MaterialDiag]   Shader "
                f"{shader_path}: id={shader_id} impl={implementation} mdl={mdl_asset} subId={mdl_subid} diffuse={diffuse}",
                flush=True,
            )

    print(
        f"[MaterialDiag] Summary: meshes={mesh_count}, meshes_with_bound_material={bound_count}",
        flush=True,
    )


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
    # Warmup frames
    for _ in range(warmup):
        simulation_app.update()
    
    # Collect frames
    points_list, intensities_list = [], []
    for i in range(frames):
        simulation_app.update()
        pts, inten = sensor_builder.get_lidar_outputs(stage, return_metadata=False)
        if len(pts) > 0:
            points_list.append(pts)
            intensities_list.append(inten)
        print(f"  Frame {i + 1}/{frames}: {len(pts)} points collected")
    
    # Concatenate all frames
    if not points_list:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    
    all_points = np.concatenate(points_list, axis=0).astype(np.float32)
    all_intensities = np.concatenate(intensities_list, axis=0).astype(np.float32)
    
    return all_points, all_intensities


def _count_valid_camera_rgb_frames(rgbd_outputs) -> int:
    """Count camera outputs that contain a non-empty RGB frame."""
    valid = 0
    for output in rgbd_outputs:
        rgb = np.asarray(output.get("rgb"))
        if rgb.ndim == 3 and rgb.shape[0] > 0 and rgb.shape[1] > 0 and rgb.shape[2] >= 3:
            valid += 1
    return valid


def wait_for_camera_rgbd_outputs(
    sensor_builder: SensorBuilder,
    warmup_frames: int,
    max_extra_frames: int,
):
    """Advance the simulation until camera RGB outputs are non-empty or we time out."""
    for _ in range(max(0, warmup_frames)):
        simulation_app.update()

    outputs = sensor_builder.get_camera_rgbd_outputs()
    expected = len(getattr(sensor_builder, "cameras", []))
    valid = _count_valid_camera_rgb_frames(outputs)

    if expected == 0 or valid == expected:
        return outputs

    print(
        f"  [CameraWarmup] Initial camera readiness: {valid}/{expected} "
        f"after {warmup_frames} warmup frames",
        flush=True,
    )

    for extra_idx in range(1, max(0, max_extra_frames) + 1):
        simulation_app.update()
        outputs = sensor_builder.get_camera_rgbd_outputs()
        valid = _count_valid_camera_rgb_frames(outputs)
        if valid == expected:
            print(
                f"  [CameraWarmup] All {expected} camera frames ready after "
                f"{warmup_frames + extra_idx} warmup frames",
                flush=True,
            )
            return outputs
        if extra_idx in {1, 2, 3, 5, 10, 20, max_extra_frames}:
            print(
                f"  [CameraWarmup] Waiting for camera frames: {valid}/{expected} "
                f"ready after {warmup_frames + extra_idx} warmup frames",
                flush=True,
            )

    print(
        f"  [CameraWarmup][Warning] Proceeding with {valid}/{expected} valid camera "
        f"frames after {warmup_frames + max(0, max_extra_frames)} warmup frames",
        flush=True,
    )
    return outputs


# ============= Data Storage =============

def save_lidar_npy(
    points: np.ndarray,
    intensity: np.ndarray,
    output_path: Path,
) -> None:
    """
    Save LiDAR points and intensity as single NPY file (N, 4).
    Format: [x, y, z, intensity]
    
    Args:
        points: Point coordinates [N, 3]
        intensity: Intensity values [N]
        output_path: Output file path (.npy)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined = np.concatenate([points, intensity[:, None]], axis=1).astype(np.float32)
    np.save(output_path, combined)
    print(f"  Saved {len(combined)} points to {output_path}")


def save_camera_bundle(
    rgbd_outputs,
    pointclouds,
    metadata,
    output_dir: Path,
    depth_vis_max: float = 2.0,
) -> None:
    """Save RGB, depth, RGBD bundle, per-view point clouds, and camera metadata."""
    rgb_dir = output_dir / "rgb"
    depth_dir = output_dir / "depth"
    rgbd_dir = output_dir / "rgbd"
    pc_dir = output_dir / "camera_pointclouds"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    rgbd_dir.mkdir(parents=True, exist_ok=True)
    pc_dir.mkdir(parents=True, exist_ok=True)

    serializable = []
    positions = metadata["positions"]
    orientations = metadata["orientations"]
    extrinsics = metadata["extrinsics"]
    intrinsics = metadata["intrinsics"]
    prim_paths = metadata["prim_paths"]

    skipped_views = 0
    for idx, (output, pointcloud) in enumerate(zip(rgbd_outputs, pointclouds)):
        rgb = np.asarray(output["rgb"])
        depth = output["depth"]

        if rgb.ndim != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0 or rgb.shape[2] < 3:
            skipped_views += 1
            print(f"  [Warning] Skipping camera_{idx:02d}: invalid RGB shape {rgb.shape}")
            continue

        rgb_path = rgb_dir / f"camera_{idx:02d}.png"
        if rgb.dtype != np.uint8:
            rgb_to_save = np.clip(rgb, 0.0, 255.0)
            if rgb_to_save.max() <= 1.0:
                rgb_to_save = rgb_to_save * 255.0
            rgb_to_save = rgb_to_save.astype(np.uint8)
        else:
            rgb_to_save = rgb
        plt.imsave(rgb_path, rgb_to_save)

        if depth is not None:
            depth = np.asarray(depth, dtype=np.float32)
            np.save(depth_dir / f"camera_{idx:02d}_depth.npy", depth)
            np.savez_compressed(
                rgbd_dir / f"camera_{idx:02d}_rgbd.npz",
                rgb=rgb_to_save,
                depth=depth,
            )

            valid = np.isfinite(depth)
            if np.any(valid):
                # Absolute preview: preserves the global metric range for reference.
                clipped = np.clip(depth, 0.0, depth_vis_max)
                clipped[~valid] = depth_vis_max
                plt.imsave(
                    depth_dir / f"camera_{idx:02d}_depth_abs.png",
                    clipped,
                    cmap="viridis",
                    vmin=0.0,
                    vmax=depth_vis_max,
                )

                # Relative preview: stretch only the visible depth range in this view
                # so front/back differences on thin or slanted objects remain visible.
                valid_depth = depth[valid]
                rel_lo = float(np.percentile(valid_depth, 1.0))
                rel_hi = float(np.percentile(valid_depth, 99.0))
                if not np.isfinite(rel_lo):
                    rel_lo = float(np.min(valid_depth))
                if not np.isfinite(rel_hi):
                    rel_hi = float(np.max(valid_depth))
                if rel_hi <= rel_lo + 1e-6:
                    rel_lo = float(np.min(valid_depth))
                    rel_hi = float(np.max(valid_depth))
                if rel_hi <= rel_lo + 1e-6:
                    rel_hi = rel_lo + 1e-3

                depth_rel = (depth - rel_lo) / (rel_hi - rel_lo)
                depth_rel = np.clip(depth_rel, 0.0, 1.0)
                depth_rel[~valid] = 1.0
                plt.imsave(
                    depth_dir / f"camera_{idx:02d}_depth.png",
                    depth_rel,
                    cmap="turbo_r",
                    vmin=0.0,
                    vmax=1.0,
                )

        np.save(pc_dir / f"camera_{idx:02d}_points_world.npy", pointcloud.astype(np.float32))

        serializable.append(
            {
                "index": idx,
                "prim_path": prim_paths[idx] if idx < len(prim_paths) else "",
                "position": positions[idx].tolist() if idx < len(positions) else [],
                "orientation_xyzw": orientations[idx].tolist() if idx < len(orientations) else [],
                "extrinsic_world": extrinsics[idx].tolist() if idx < len(extrinsics) else [],
                "intrinsic": intrinsics[idx].tolist() if idx < len(intrinsics) else [],
                "rgb_path": str(rgb_path.relative_to(output_dir)),
                "depth_path": str((depth_dir / f"camera_{idx:02d}_depth.npy").relative_to(output_dir)) if depth is not None else None,
                "depth_preview_abs_path": str((depth_dir / f"camera_{idx:02d}_depth_abs.png").relative_to(output_dir)) if depth is not None else None,
                "rgbd_path": str((rgbd_dir / f"camera_{idx:02d}_rgbd.npz").relative_to(output_dir)) if depth is not None else None,
                "pointcloud_world_path": str((pc_dir / f"camera_{idx:02d}_points_world.npy").relative_to(output_dir)),
                "point_count": int(pointcloud.shape[0]),
            }
        )

    np.savez_compressed(
        output_dir / "camera_metadata.npz",
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        positions=positions,
        orientations=orientations,
    )
    with open(output_dir / "camera_metadata.json", "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    print(f"  Saved camera bundle for {len(serializable)} views")
    if skipped_views:
        print(f"  [Warning] Skipped {skipped_views} camera views due to invalid RGB frames")
    if len(serializable) == 0:
        raise RuntimeError("No valid camera RGB frames were produced.")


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
    ax.set_xlim(-0.2, 0.2)
    ax.set_ylim(-0.2, 0.2)
    ax.set_zlim(-0.2, 0.2)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved visualization: {output_path}")


# ============= Main Processing =============

def process_usd_file(
    usd_path: Path,
    output_root: Path,
    config: dict,
) -> bool:
    """
    Process a single USD file: setup → collect → save → visualize.
    
    Saves LiDAR points as [N, 4] array: [x, y, z, intensity]
    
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
    
    Returns:
        True if successful, False otherwise
    """
    try:
        print(f"\n[Processing] {usd_path.stem}")
        
        # 1. Initialize stage and USD
        ctx = omni.usd.get_context()
        stage = ctx.get_stage()
        object_path = setup_stage(stage, usd_path, add_ground=config.get("add_ground_plane", False))

        # Prepare output directory early so we can optionally export the stage
        # before any sensor collection happens.
        output_dir = output_root / usd_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            camera_seed = int(usd_path.stem)
        except ValueError:
            digest = hashlib.sha1(usd_path.stem.encode("utf-8")).hexdigest()[:8]
            camera_seed = int(digest, 16)

        # 2. Build sensors
        sensor_builder = SensorBuilder(
            num_lidars=config["num_lidars"],
            num_cameras=config["num_cameras"],
            distance_lidar=config["lidar_distance"],
            distance_camera=config["camera_distance"],
            include_bottom_lidar=config.get("include_bottom", True),
            camera_seed=camera_seed,
        )
        sensor_builder.build_sensors(stage)
        print(f"  Built {config['num_lidars']} LiDARs and {config['num_cameras']} cameras")

        if config.get("save_debug_stage", False):
            debug_stage_path = output_dir / f"{usd_path.stem}_pre_sampling_stage.usda"
            stage.GetRootLayer().Export(str(debug_stage_path))
            print(f"  Saved pre-sampling stage to {debug_stage_path}", flush=True)

        if config.get("diagnose_materials", False):
            diagnose_material_bindings(stage, object_path)
            print(f"[Success] {usd_path.stem} (material diagnostics only)")
            return True
        
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        try:
            # 3. Collect LiDAR points (optional)
            if config["num_lidars"] > 0:
                points, intensities = collect_lidar_points(
                    stage,
                    sensor_builder,
                    frames=config["frames"],
                    warmup=config["warmup"],
                )

                if len(points) == 0:
                    raise RuntimeError(f"No LiDAR returns for {usd_path}")

                print(f"  Collected {len(points)} total points")

                # 4. Save LiDAR data (points + intensity as single [N,4] array)
                save_lidar_npy(points, intensities, output_dir / f"{usd_path.stem}.npy")

                # 5. Visualize (optional)
                if config.get("visualize", False):
                    visualize_lidar(points, intensities, output_dir / f"{usd_path.stem}_viz.png")
            else:
                print("  Skipping LiDAR collection (num_lidars=0)", flush=True)
                for _ in range(config["warmup"]):
                    simulation_app.update()

            # 6. Capture RGBD bundle (optional)
            if config["num_cameras"] > 0:
                rgbd_outputs = wait_for_camera_rgbd_outputs(
                    sensor_builder,
                    warmup_frames=config["camera_warmup"],
                    max_extra_frames=config.get("camera_ready_timeout", 60),
                )
                pointclouds = sensor_builder.get_camera_pointclouds(
                    rgbd_outputs,
                    max_depth=config["camera_max_depth"],
                )
                save_camera_bundle(
                    rgbd_outputs,
                    pointclouds,
                    sensor_builder.get_camera_metadata(),
                    output_dir,
                    depth_vis_max=config["camera_max_depth"],
                )
        finally:
            timeline.stop()

        print(f"[Success] {usd_path.stem}")
        return True
        
    except Exception as e:
        print(f"[Error] Failed to process {usd_path.stem}: {e}", flush=True)
        traceback.print_exc()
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
        "--cameras", type=int, default=8,
        help="Number of RGBD cameras to spawn."
    )
    parser.add_argument(
        "--lidar-distance", type=float, default=0.6,
        help="Radius to position LiDARs around object."
    )
    parser.add_argument(
        "--camera-distance", type=float, default=0.5,
        help="Radius to position cameras around object."
    )
    parser.add_argument(
        "--camera-warmup", type=int, default=3,
        help="Additional warmup frames before grabbing RGBD outputs."
    )
    parser.add_argument(
        "--camera-ready-timeout", type=int, default=60,
        help="Maximum extra simulation frames to wait for non-empty camera RGB outputs."
    )
    parser.add_argument(
        "--camera-max-depth", type=float, default=2.0,
        help="Depth cap used for RGBD point cloud export and depth visualization."
    )
    parser.add_argument(
        "--ground-plane", action="store_true",
        help="Add a large ground plane beneath the object for RGB rendering."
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
        help="Export a USD stage with object + sensors before any sampling/collection."
    )
    parser.add_argument(
        "--diagnose-materials", action="store_true",
        help="Only inspect runtime material bindings/shaders and exit without sensor collection."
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
        "num_cameras": args.cameras,
        "lidar_distance": args.lidar_distance,
        "camera_distance": args.camera_distance,
        "camera_warmup": args.camera_warmup,
        "camera_ready_timeout": args.camera_ready_timeout,
        "camera_max_depth": args.camera_max_depth,
        "add_ground_plane": args.ground_plane,
        "include_bottom": args.include_bottom,
        "visualize": args.visualize,
        "save_debug_stage": args.save_debug_stage,
        "diagnose_materials": args.diagnose_materials,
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
    
    print(f"\n[Main] Processing {len(tasks)} USD file(s)", flush=True)
    print(f"[Main] Output directory: {base_out_dir}", flush=True)
    
    # Process each task
    successful = 0
    for usd_path in tasks:
        if process_usd_file(usd_path, base_out_dir, config):
            successful += 1
    
    print(f"\n[Summary] {successful}/{len(tasks)} files processed successfully", flush=True)
    simulation_app.close()
    if successful != len(tasks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
