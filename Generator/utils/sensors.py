import omni
import omni.replicator.core as rep
from isaacsim.sensors.camera import Camera
from .utils import check_valid_quat, quat_from_euler, transform_local_to_world
import isaacsim.core.utils.numpy.rotations as rot_utils
import numpy as np
from pxr import UsdGeom, Usd, Sdf


class SensorBuilder:
    """Utility class for creating and managing sensors in the simulation environment.

    This class provides methods to create and manage various types of sensors,
    such as LiDARs, cameras in the Isaac Sim environment.
    """

    def __init__(
        self,
        num_lidars=5,
        num_cameras=5,
        lidar_positions=None,
        camera_positions=None,
        distance_lidar=3.0,
        distance_camera=2.5,
        include_bottom_lidar=True,
        camera_seed=None,
    ):
        self.Num_LiDARs = num_lidars
        self.Num_Cameras = num_cameras
        self.distance_lidar = distance_lidar
        self.distance_camera = distance_camera
        self.include_bottom_lidar = include_bottom_lidar
        self.camera_seed = camera_seed

        if lidar_positions is not None:
            if len(lidar_positions) != num_lidars:
                raise ValueError("Length of lidar positions must match number of lidars.")
            self.LiDAR_Positions = lidar_positions
        else:
            if self.Num_LiDARs != 0:
                self.LiDAR_Positions = self.generate_random_position(
                    num_lidars,
                    distance_lidar=self.distance_lidar,
                    is_lidar=True,
                    include_bottom=self.include_bottom_lidar,
                )

        if camera_positions is not None:
            if len(camera_positions) != num_cameras:
                raise ValueError("Length of camera positions must match number of cameras.")
            self.Camera_Positions = camera_positions
        else:
            if self.Num_Cameras != 0:
                self.Camera_Positions = self.generate_random_position(
                    num_cameras,
                    distance_camera=self.distance_camera,
                    is_lidar=False,
                    randomize=True,
                    rng_seed=self.camera_seed,
                )

    def build_sensors(self, stage, parent_path="/World/sensors"):
        if self.Num_LiDARs != 0:
            self.create_lidars(self.LiDAR_Positions, stage, parent_path=parent_path)
        if self.Num_Cameras != 0:
            self.create_cameras(self.Camera_Positions, stage, parent_path=parent_path)
        return None

    def _fibonacci_sphere_sampling(self, num_points, distance):
        """Generate uniformly distributed points on a sphere using Fibonacci sphere algorithm."""
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))
        positions = []
        normals = []

        for i in range(num_points):
            y = 1.0 - (2.0 * i) / (num_points - 1) if num_points > 1 else 0.0
            radius_at_y = np.sqrt(1.0 - y * y)
            theta = golden_angle * i
            x = np.cos(theta) * radius_at_y * distance
            z = np.sin(theta) * radius_at_y * distance
            y = y * distance
            position = (x, y, z)
            normal = (x / distance, y / distance, z / distance)
            positions.append(position)
            normals.append(normal)

        return positions, normals

    def _position_to_orientation(self, position, is_lidar=True):
        """Convert a sphere position to a sensor orientation pointing toward the center."""
        pos_array = np.array(position)
        forward = -pos_array / (np.linalg.norm(pos_array) + 1e-6)
        yaw = np.degrees(np.arctan2(forward[1], forward[0]))
        pitch = np.degrees(np.arcsin(-forward[2]))
        roll = 0

        if is_lidar:
            orientation = quat_from_euler(yaw, pitch, roll)
        else:
            orientation = rot_utils.euler_angles_to_quats(np.array([roll, pitch, yaw]), degrees=True)

        return orientation

    def _axis_aligned_lidar_positions(self, distance):
        """Return six deterministic axis-aligned LiDAR poses facing the origin."""
        positions = [
            (distance, 0.0, 0.0),
            (-distance, 0.0, 0.0),
            (0.0, distance, 0.0),
            (0.0, -distance, 0.0),
            (0.0, 0.0, distance),
            (0.0, 0.0, -distance),
        ]

        sensor_configs = dict()
        for i, position in enumerate(positions):
            orientation = self._position_to_orientation(position, is_lidar=True)
            sensor_configs[f"sensor_{i}"] = (position, orientation)
        return sensor_configs

    def _random_rotation_matrix(self, rng):
        """Generate a random rotation matrix from a uniformly sampled quaternion."""
        quat = rng.normal(size=4)
        quat = quat / (np.linalg.norm(quat) + 1e-8)
        w, x, y, z = quat
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float32,
        )

    def generate_random_position(
        self,
        num_sensors,
        distance_lidar=3.0,
        distance_camera=2.5,
        is_lidar=True,
        include_bottom=False,
        randomize=False,
        rng_seed=None,
    ):
        """Generate uniformly distributed positions and orientations using Fibonacci sphere sampling."""
        sensor_configs = dict()
        distance = distance_lidar if is_lidar else distance_camera
        positions, normals = self._fibonacci_sphere_sampling(num_sensors, distance)

        if randomize:
            rng = np.random.default_rng(rng_seed)
            rot = self._random_rotation_matrix(rng)
            positions = [tuple((rot @ np.asarray(pos, dtype=np.float32)).tolist()) for pos in positions]
            normals = [tuple((rot @ np.asarray(normal, dtype=np.float32)).tolist()) for normal in normals]

        for i, (position, normal) in enumerate(zip(positions, normals)):
            orientation = self._position_to_orientation(position, is_lidar=is_lidar)
            sensor_configs[f"sensor_{i}"] = (position, orientation)

        return sensor_configs

    def create_lidars(self, configs, stage, parent_path="/World/sensors"):
        """Create LiDAR sensors in the simulation environment based on provided configurations."""
        lidars = []
        render_products = []
        annotators = []

        for name, (pos, quat) in configs.items():
            path = f"{parent_path}/{name}_Lidar"
            _, sensor = omni.kit.commands.execute(
                "IsaacSensorCreateRtxLidar",
                path=path,
                parent=None,
                config="OS0",
                variant="OS0_REV7_128ch10hz2048res",
                translation=pos,
                orientation=quat,
                visualize=False,
                force_camera_prim=False,
            )

            if sensor is None:
                print(
                    f"[SensorBuilder][Warning] OmniLidar creation failed for {path} "
                    f"(Isaac Sim assets likely missing). Falling back to default OmniLidar.",
                    flush=True,
                )
                _, sensor = omni.kit.commands.execute(
                    "IsaacSensorCreateRtxLidar",
                    path=path,
                    parent=None,
                    translation=pos,
                    orientation=quat,
                    visualize=False,
                    force_camera_prim=False,
                )

            if sensor is None:
                print(f"[SensorBuilder][Error] Both sensor creation paths failed for {path}. Skipping.", flush=True)
                continue

            sensor_prim = stage.GetPrimAtPath(sensor.GetPath())
            sensor_prim.GetAttribute("visibility").Set(UsdGeom.Tokens.invisible)
            sensor_prim = stage.GetPrimAtPath(path)
            sensor_prim.GetAttribute("visibility").Set(UsdGeom.Tokens.invisible)

            try:
                aux_attr = sensor_prim.GetAttribute("omni:sensor:Core:auxOutputType")
                if not aux_attr or not aux_attr.IsValid():
                    aux_attr = sensor_prim.CreateAttribute(
                        "omni:sensor:Core:auxOutputType",
                        Sdf.ValueTypeNames.Token,
                    )
                aux_attr.Set("EXTRA")

                min_attr = sensor_prim.GetAttribute("minRange")
                if not min_attr or not min_attr.IsValid():
                    min_attr = sensor_prim.CreateAttribute("minRange", Sdf.ValueTypeNames.Float)
                min_attr.Set(0.02)
                max_attr = sensor_prim.GetAttribute("maxRange")
                if not max_attr or not max_attr.IsValid():
                    max_attr = sensor_prim.CreateAttribute("maxRange", Sdf.ValueTypeNames.Float)
                max_attr.Set(2.0)
            except Exception as exc:
                print(f"[SensorBuilder][Warning] Failed to set min/max range for {sensor.GetPath()}: {exc}")

            render_product = rep.create.render_product(sensor.GetPath(), resolution=(1024, 1024))
            annotator = rep.AnnotatorRegistry.get_annotator("IsaacCreateRTXLidarScanBuffer")
            annotator.initialize(
                outputDistance=True,
                outputAzimuth=True,
                outputIntensity=True,
                outputElevation=True,
            )
            annotator.attach([render_product.path])
            render_products.append(render_product)
            lidars.append(sensor)
            annotators.append(annotator)
            print("[SensorBuilder] Created LiDAR sensor at:", path)

        self.lidar_render_products = render_products
        self.lidar_rp = list(zip(annotators, lidars))
        return None

    def create_cameras(self, configs, stage, parent_path="/World/sensors"):
        """Create camera sensors in the simulation environment based on provided configurations."""
        cameras = []
        extrinsics = []
        intrinsics = []
        positions = []
        orientations = []
        prim_paths = []

        for name, (pos, quat) in configs.items():
            path = f"{parent_path}/{name}_Camera"
            camera = Camera(
                prim_path=path,
                position=pos,
                orientation=quat,
                resolution=(800, 600),
                frequency=20,
            )
            prim = stage.GetPrimAtPath(path)
            prim.GetAttribute("focalLength").Set(24.0)
            prim.GetAttribute("horizontalAperture").Set(36.0)
            prim.GetAttribute("verticalAperture").Set(24.0)
            camera.set_clipping_range(0.001, 100.0)
            camera.initialize()
            if hasattr(camera, "add_rgba_to_frame"):
                try:
                    camera.add_rgba_to_frame()
                except Exception as exc:
                    print(f"[SensorBuilder][Warning] Failed to enable RGBA for {path}: {exc}")
            if hasattr(camera, "add_distance_to_image_plane_to_frame"):
                try:
                    camera.add_distance_to_image_plane_to_frame()
                except Exception as exc:
                    print(f"[SensorBuilder][Warning] Failed to enable distance_to_image_plane for {path}: {exc}")
            if hasattr(camera, "add_distance_to_camera_to_frame"):
                try:
                    camera.add_distance_to_camera_to_frame()
                except Exception:
                    pass

            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
            extrinsics.append(np.array(xf, dtype=np.float32))
            try:
                intr = np.asarray(camera.get_intrinsics_matrix(), dtype=np.float32)
            except Exception:
                focal = prim.GetAttribute("focalLength").Get()
                horiz_ap = prim.GetAttribute("horizontalAperture").Get()
                vert_ap = prim.GetAttribute("verticalAperture").Get()
                intr = np.array(
                    [
                        [focal, 0, horiz_ap / 2.0],
                        [0, focal, vert_ap / 2.0],
                        [0, 0, 1],
                    ],
                    dtype=np.float32,
                )
            intrinsics.append(intr)
            cameras.append(camera)
            positions.append(np.asarray(pos, dtype=np.float32))
            orientations.append(np.asarray(quat, dtype=np.float32))
            prim_paths.append(path)
            print(f"[SensorBuilder] Created Isaac Camera at {path} with position: {pos}, orientation: {quat}")

        self.cameras = cameras
        self.camera_extrinsics = np.stack(extrinsics, axis=0) if extrinsics else np.zeros((0, 4, 4), dtype=np.float32)
        self.camera_intrinsics = np.stack(intrinsics, axis=0) if intrinsics else np.zeros((0, 3, 3), dtype=np.float32)
        self.camera_positions = np.stack(positions, axis=0) if positions else np.zeros((0, 3), dtype=np.float32)
        self.camera_orientations = np.stack(orientations, axis=0) if orientations else np.zeros((0, 4), dtype=np.float32)
        self.camera_paths = prim_paths
        return None

    def _get_camera_resolution(self, camera):
        """Return camera resolution as (width, height) when available."""
        resolution = None
        if hasattr(camera, "get_resolution"):
            try:
                resolution = camera.get_resolution()
            except Exception:
                resolution = None
        if resolution is None and hasattr(camera, "_resolution"):
            resolution = getattr(camera, "_resolution")
        if resolution is None:
            return None
        resolution = tuple(int(v) for v in resolution)
        if len(resolution) != 2:
            return None
        return resolution

    def _reshape_camera_rgba(self, rgba, camera):
        """Normalize camera RGBA output to HxWx4 or HxWx3 array when possible."""
        if rgba is None:
            return None
        arr = np.asarray(rgba)
        if arr.size == 0:
            return None
        if arr.ndim == 3:
            if arr.shape[2] >= 3:
                return arr
            return None
        if arr.ndim != 1:
            return None

        resolution = self._get_camera_resolution(camera)
        if resolution is None:
            return None
        width, height = resolution
        if arr.size == height * width * 4:
            return arr.reshape(height, width, 4)
        if arr.size == height * width * 3:
            return arr.reshape(height, width, 3)
        return None

    def _get_camera_rgb(self, camera):
        """Fetch RGB image from camera with shape and empty-frame guards."""
        rgba = None
        if hasattr(camera, "get_rgba"):
            try:
                rgba = camera.get_rgba()
            except Exception:
                rgba = None

        image = self._reshape_camera_rgba(rgba, camera)
        if image is None and hasattr(camera, "get_current_frame"):
            try:
                frame = camera.get_current_frame()
            except Exception:
                frame = None
            if isinstance(frame, dict):
                for key in ("rgba", "rgb"):
                    if key in frame and frame[key] is not None:
                        image = self._reshape_camera_rgba(frame[key], camera)
                        if image is not None:
                            break
        if image is None:
            return None
        return np.asarray(image[:, :, :3])

    def _get_camera_depth(self, camera):
        """Fetch depth image from an Isaac camera using the best available API."""
        if hasattr(camera, "get_depth"):
            try:
                depth = camera.get_depth()
                if depth is not None:
                    return np.asarray(depth, dtype=np.float32)
            except TypeError:
                pass
            except Exception:
                pass

        if hasattr(camera, "get_current_frame"):
            try:
                frame = camera.get_current_frame()
            except Exception:
                frame = None
            if isinstance(frame, dict):
                for key in ("distance_to_image_plane", "distance_to_camera", "depth"):
                    if key in frame and frame[key] is not None:
                        return np.asarray(frame[key], dtype=np.float32)
        return None

    def get_camera_outputs(self):
        """Get RGB outputs from all created cameras."""
        images = []
        for camera in self.cameras:
            image = self._get_camera_rgb(camera)
            if image is None:
                image = np.zeros((0, 0, 3), dtype=np.uint8)
            images.append(image)
        return images

    def get_camera_rgbd_outputs(self):
        """Get RGB and depth outputs from all created cameras."""
        outputs = []
        for idx, camera in enumerate(self.cameras):
            rgb = self._get_camera_rgb(camera)
            if rgb is None:
                rgb = np.zeros((0, 0, 3), dtype=np.uint8)
            depth = self._get_camera_depth(camera)
            outputs.append({"index": idx, "rgb": rgb, "depth": depth})
        return outputs

    def get_camera_transforms(self):
        """Return cached camera extrinsics and intrinsics."""
        return self.camera_extrinsics, self.camera_intrinsics

    def get_camera_metadata(self):
        """Return cached camera metadata for downstream export."""
        return {
            "extrinsics": self.camera_extrinsics,
            "intrinsics": self.camera_intrinsics,
            "positions": self.camera_positions,
            "orientations": self.camera_orientations,
            "prim_paths": list(getattr(self, "camera_paths", [])),
        }

    def get_camera_pointclouds(self, rgbd_outputs, max_depth=None):
        """Back-project depth maps into world-frame point clouds for each camera."""
        pointclouds = []
        for camera, output in zip(self.cameras, rgbd_outputs):
            depth = output.get("depth")
            if depth is None:
                pointclouds.append(np.zeros((0, 3), dtype=np.float32))
                continue

            depth = np.asarray(depth, dtype=np.float32)
            if depth.ndim != 2:
                pointclouds.append(np.zeros((0, 3), dtype=np.float32))
                continue

            height, width = depth.shape
            grid_x, grid_y = np.meshgrid(
                np.arange(width, dtype=np.float32),
                np.arange(height, dtype=np.float32),
            )
            image_coords = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=-1)
            depth_flat = depth.reshape(-1)

            valid = np.isfinite(depth_flat) & (depth_flat > 0.0)
            if max_depth is not None:
                valid &= depth_flat <= max_depth

            if not np.any(valid):
                pointclouds.append(np.zeros((0, 3), dtype=np.float32))
                continue

            world_points = camera.get_world_points_from_image_coords(
                image_coords[valid],
                depth_flat[valid],
            )
            pointclouds.append(np.asarray(world_points, dtype=np.float32))

        return pointclouds

    def _extract_lidar_points_and_intensity(self, data, sensor_path, source_label):
        """Normalize annotator output into point and intensity arrays."""
        if not data:
            return None, None

        raw_points = data.get("data")
        if raw_points is None:
            print(f"[SensorBuilder][Debug] {source_label} missing 'data' for {sensor_path}", flush=True)
            return None, None

        points_local = np.array(raw_points)
        if points_local.size == 0:
            return None, None

        if points_local.ndim == 1:
            size = points_local.size
            if size % 3 == 0:
                points_local = points_local.reshape((-1, 3))
            elif size % 4 == 0:
                points_local = points_local.reshape((-1, 4))[:, :3]
            else:
                print(
                    f"[SensorBuilder][Warning] Unexpected {source_label} data shape for {sensor_path}: {points_local.shape}",
                    flush=True,
                )
                return None, None

        if points_local.ndim != 2 or points_local.shape[1] < 3:
            print(
                f"[SensorBuilder][Warning] {source_label} data has fewer than 3 cols for {sensor_path}: {points_local.shape}",
                flush=True,
            )
            return None, None

        intensity_raw = data.get("intensity")
        if intensity_raw is None:
            intensity = np.ones((points_local.shape[0],), dtype=np.float32)
        else:
            intensity = np.array(intensity_raw)
            if intensity.ndim == 0 or intensity.size == 0:
                print(
                    f"[SensorBuilder][Warning] Empty intensity in {source_label} for {sensor_path}, using ones",
                    flush=True,
                )
                intensity = np.ones((points_local.shape[0],), dtype=np.float32)
            else:
                if intensity.ndim > 1:
                    intensity = intensity.reshape(-1)
                if intensity.size != points_local.shape[0]:
                    min_len = min(intensity.size, points_local.shape[0])
                    points_local = points_local[:min_len]
                    intensity = intensity[:min_len]

        if points_local.shape[0] == 0:
            return None, None

        return points_local, intensity.astype(np.float32)

    def get_lidar_outputs(self, stage, return_metadata=False):
        """Get the LiDAR scan data from all created LiDAR sensors."""
        print("[Debug][SensorBuilder] Enter get_lidar_outputs()", flush=True)
        scan_points = []
        scan_intensities = []
        for annotator, sensor in self.lidar_rp:
            sensor_path = sensor.GetPath()
            print(f"[Debug][SensorBuilder] {sensor_path}: before ScanBuffer get_data()", flush=True)
            data = annotator.get_data()
            print(f"[Debug][SensorBuilder] {sensor_path}: after ScanBuffer get_data()", flush=True)
            points_local, intensity = self._extract_lidar_points_and_intensity(
                data, sensor_path, "ScanBuffer"
            )

            print(f"[Debug][SensorBuilder] {sensor_path}: ScanBuffer points is None? {points_local is None}", flush=True)

            if points_local is not None:
                lidar_prim = stage.GetPrimAtPath(sensor_path)
                points_world = transform_local_to_world(points_local, lidar_prim)
                scan_points.append(points_world)
                scan_intensities.append(intensity)

        if len(scan_points) != 0 and len(scan_intensities) != 0:
            scan_points = np.concatenate(scan_points, axis=0)
            scan_intensities = np.concatenate(scan_intensities, axis=0)
        else:
            scan_points = np.zeros((0, 3), dtype=np.float32)
            scan_intensities = np.zeros((0,), dtype=np.float32)
        print("[Debug][SensorBuilder] Leave get_lidar_outputs()", flush=True)
        return scan_points, scan_intensities
