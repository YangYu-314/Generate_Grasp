from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from isaacsim import SimulationApp


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal RTX LiDAR test using official LidarRtx API.")
    parser.add_argument("--usd", required=True, help="Absolute path to the object USD.")
    parser.add_argument("--output-dir", required=True, help="Output directory for debug artifacts.")
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--distance", type=float, default=0.6)
    parser.add_argument("--config-file", default="OS0_REV7_128ch10hz2048res")
    return parser.parse_args()


args = parse_args()
simulation_app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import omni
import omni.syntheticdata
import omni.timeline
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.utils.stage import create_new_stage_async, update_stage_async
from isaacsim.sensors.rtx import LidarRtx
from pxr import Gf, UsdGeom

from Generator.utils.utils import quat_from_euler


def quat_to_wxyz(quat: Gf.Quatd | Gf.Quatf):
    imag = quat.GetImaginary()
    return np.array([quat.GetReal(), imag[0], imag[1], imag[2]], dtype=np.float32)


def count_points(data) -> int:
    if data is None:
        return 0
    if isinstance(data, dict):
        if "data" in data and data["data"] is not None:
            arr = np.asarray(data["data"])
            if arr.size == 0:
                return 0
            if arr.ndim == 1:
                if arr.size % 3 == 0:
                    return arr.size // 3
                if arr.size % 4 == 0:
                    return arr.size // 4
                return arr.size
            return arr.shape[0]
        return 0
    arr = np.asarray(data)
    if arr.size == 0:
        return 0
    if arr.ndim == 1:
        if arr.size % 3 == 0:
            return arr.size // 3
        if arr.size % 4 == 0:
            return arr.size // 4
        return arr.size
    return arr.shape[0]


def save_array(path: Path, data):
    if data is None:
        return
    arr = np.asarray(data)
    if arr.size == 0:
        return
    np.save(path, arr)


def get_bbox_info(stage, prim_path: str):
    prim = stage.GetPrimAtPath(prim_path)
    imageable = UsdGeom.Imageable(prim)
    bbox_cache = UsdGeom.BBoxCache(0.0, [UsdGeom.Tokens.default_], useExtentsHint=True)
    world_bound = bbox_cache.ComputeWorldBound(imageable)
    rng = world_bound.ComputeAlignedBox()
    minimum = np.array(rng.GetMin(), dtype=np.float64)
    maximum = np.array(rng.GetMax(), dtype=np.float64)
    size = maximum - minimum
    center = 0.5 * (minimum + maximum)
    diag = float(np.linalg.norm(size))
    return {
        "min": minimum.tolist(),
        "max": maximum.tolist(),
        "size": size.tolist(),
        "center": center.tolist(),
        "diag": diag,
    }


async def main():
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    await create_new_stage_async()
    world = World(stage_units_in_meters=1.0)
    await world.initialize_simulation_context_async()
    await update_stage_async()

    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Assets")
    obj = UsdGeom.Xform.Define(stage, "/World/Assets/object")
    obj.GetPrim().GetReferences().AddReference(str(Path(args.usd).resolve()))
    await update_stage_async()
    await world.reset_async()
    await update_stage_async()

    bbox = get_bbox_info(stage, "/World/Assets/object")
    print(f"[OfficialLidar] bbox={json.dumps(bbox)}", flush=True)

    configs = {
        "pos_x": ((args.distance, 0.0, 0.0), quat_to_wxyz(quat_from_euler(180.0, 0.0, 0.0))),
        "neg_x": ((-args.distance, 0.0, 0.0), quat_to_wxyz(quat_from_euler(0.0, 0.0, 0.0))),
        "pos_y": ((0.0, args.distance, 0.0), quat_to_wxyz(quat_from_euler(-90.0, 0.0, 0.0))),
        "neg_y": ((0.0, -args.distance, 0.0), quat_to_wxyz(quat_from_euler(90.0, 0.0, 0.0))),
        "pos_z": ((0.0, 0.0, args.distance), quat_to_wxyz(quat_from_euler(0.0, -90.0, 0.0))),
        "neg_z": ((0.0, 0.0, -args.distance), quat_to_wxyz(quat_from_euler(0.0, 90.0, 0.0))),
    }

    lidars = []
    for name, (pos, quat) in configs.items():
        prim_path = f"/World/sensors/{name}_Lidar"
        lidar = LidarRtx(
            prim_path=prim_path,
            name=name,
            position=np.array(pos, dtype=np.float32),
            orientation=np.array(quat, dtype=np.float32),
            config_file_name=args.config_file,
        )
        lidar.initialize()
        lidar.attach_annotator(
            "IsaacCreateRTXLidarScanBuffer",
            outputDistance=True,
            outputAzimuth=True,
            outputIntensity=True,
            outputElevation=True,
            outputNormal=True,
        )
        lidar.attach_annotator("IsaacExtractRTXSensorPointCloudNoAccumulator")
        lidars.append(lidar)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()

    for _ in range(args.warmup):
        for lidar in lidars:
            await omni.syntheticdata.sensors.next_render_simulation_async(lidar.get_render_product_path())

    frame_summaries = []
    latest_scan = {}
    latest_pc = {}
    nonzero_scan_frames = 0
    nonzero_pc_frames = 0

    for frame_idx in range(1, args.frames + 1):
        frame_scan_total = 0
        frame_pc_total = 0
        per_sensor = {}
        for lidar in lidars:
            await omni.syntheticdata.sensors.next_render_simulation_async(lidar.get_render_product_path())
            scan_data = lidar.get_annotators()["IsaacCreateRTXLidarScanBuffer"].get_data()
            pc_data = lidar.get_annotators()["IsaacExtractRTXSensorPointCloudNoAccumulator"].get_data()
            scan_count = count_points(scan_data)
            pc_count = count_points(pc_data)
            frame_scan_total += scan_count
            frame_pc_total += pc_count
            per_sensor[lidar.name] = {
                "scan_buffer_points": scan_count,
                "pointcloud_points": pc_count,
            }
            if scan_count > 0:
                latest_scan[lidar.name] = scan_data.get("data") if isinstance(scan_data, dict) else scan_data
            if pc_count > 0:
                latest_pc[lidar.name] = pc_data.get("data") if isinstance(pc_data, dict) else pc_data

        if frame_scan_total > 0:
            nonzero_scan_frames += 1
        if frame_pc_total > 0:
            nonzero_pc_frames += 1
        print(
            f"[OfficialLidar] frame={frame_idx} scan_buffer_points={frame_scan_total} pointcloud_points={frame_pc_total}",
            flush=True,
        )
        frame_summaries.append(
            {
                "frame": frame_idx,
                "scan_buffer_points": frame_scan_total,
                "pointcloud_points": frame_pc_total,
                "per_sensor": per_sensor,
            }
        )

    timeline.stop()

    summary = {
        "usd": str(Path(args.usd).resolve()),
        "config_file": args.config_file,
        "distance": args.distance,
        "frames": args.frames,
        "warmup": args.warmup,
        "bbox": bbox,
        "nonzero_scan_frames": nonzero_scan_frames,
        "nonzero_pointcloud_frames": nonzero_pc_frames,
        "frame_summaries": frame_summaries,
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, data in latest_scan.items():
        save_array(output_dir / f"{name}_scan_buffer.npy", data)
    for name, data in latest_pc.items():
        save_array(output_dir / f"{name}_pointcloud.npy", data)

    world.clear_instance()
    await update_stage_async()


try:
    import asyncio

    asyncio.get_event_loop().run_until_complete(main())
finally:
    simulation_app.close()
