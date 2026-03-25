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

    Attributes:
        Num_LiDARs (int): The number of LiDAR sensors to create, default is 5.
        Num_Cameras (int): The number of camera sensors to create, default is 0.
        LiDAR_Positions (list[tuple, tuple]): A list of tuples defining the positions and orientations (Quat) of each LiDAR sensor, 
                                if empty, random positions will be used.
        Camera_Positions (list[tuple, tuple]): A list of tuples defining the positions and orientations (Quat) of each camera sensor,
                                if empty, random positions will be used.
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
            # elif not all(check_valid_quat(pos[1]) for pos in lidar_positions):
            #     raise ValueError("One or more LiDAR orientations are not valid quaternions.")
            else:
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
            # elif not all(check_valid_quat(pos[1]) for pos in camera_positions):
            #     raise ValueError("One or more Camera orientations are not valid quaternions.")
            else:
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
        """Build and create the sensors in the simulation environment.

        Args:
            distance (float): Distance from the origin to place the sensors if random positions are generated.
        
        Returns:
            lidar_render_products (list): A list of render products associated with the created LiDAR sensors.
            camera_render_products (list): A list of render products associated with the created camera sensors.
        """
        lidar_render_products = None, None
        camera_render_products = None
        
        if self.Num_LiDARs != 0:
            lidar_render_products = self.create_lidars(self.LiDAR_Positions, stage, parent_path=parent_path)
        if self.Num_Cameras != 0:
            camera_render_products = self.create_cameras(self.Camera_Positions, stage, parent_path=parent_path)

        return None



    # ========== BACKUP: Old random position generation method ==========
    # def generate_random_position(self, num_sensors, distance_lidar=3.0, distance_camera=2.5, is_lidar=True, include_bottom=False):
    #     """Generate random positions and orientations for sensors around the origin.
    #
    #     Note:
    #         Default orientation for LiDARs is + X, while for cameras it is - Z.
    #
    #     Args:
    #         num_sensors (int): Number of sensors to generate positions for.
    #         distance (float): Distance from the origin to place the sensors.
    #         is_lidar (bool): Whether the sensors are LiDARs or cameras (affects orientation).
    #         
    #     Returns:
    #         sensor_configs (dict[tuple, tuple]): A list of tuples containing position and orientation (Quat) for each sensor.
    #     """
    #
    #     sensor_configs = dict()
    #     if is_lidar:
    #         sensor_configs["top"] = ((0, 0, distance_lidar), quat_from_euler(0, 90, 0))
    #         if include_bottom:
    #             sensor_configs["bottom"] = ((0, 0, -distance_lidar), quat_from_euler(0, -90, 0))
    #     else:
    #         sensor_configs["top"] = ((0, 0, distance_camera), rot_utils.euler_angles_to_quats(np.array([0, 90, 0]), degrees=True))
    #
    #     remaining = max(num_sensors - len(sensor_configs), 0)
    #     yaw_angles = np.linspace(0, 360, remaining, endpoint=False) if remaining > 0 else []
    #
    #     # Determine the pitch angles randomly within specified ranges
    #     pitch_angles = np.random.uniform(30, 60, remaining) if remaining > 0 else []
    #
    #     # Roll angles are fixed at 0 for all sensors Temporarily
    #     roll_angles = np.zeros(remaining)
    #
    #     for yaw, pitch, roll in zip(yaw_angles, pitch_angles, roll_angles):
    #         if is_lidar:
    #             distance = distance_lidar
    #             orientation = quat_from_euler(yaw, pitch, roll)
    #
    #         else:
    #             distance = distance_camera
    #             orientation = rot_utils.euler_angles_to_quats(np.array([roll, pitch, yaw+180]), degrees=True)
    #         x = distance * np.cos(np.radians(yaw)) * np.cos(np.radians(pitch))
    #         y = distance * np.sin(np.radians(yaw)) * np.cos(np.radians(pitch))
    #         z = distance * np.sin(np.radians(pitch))
    #         position = (x, y, z)
    #
    #         sensor_configs[f"sensor_{len(sensor_configs)}"] = (position, orientation)
    #     return sensor_configs
    # ===================================================================

    def _fibonacci_sphere_sampling(self, num_points, distance):
        """Generate uniformly distributed points on a sphere using Fibonacci sphere algorithm.
        
        Args:
            num_points (int): Number of points to generate on the sphere.
            distance (float): Radius of the sphere.
            
        Returns:
            positions (list): List of (x, y, z) positions on the sphere.
            normals (list): List of (nx, ny, nz) normal vectors pointing outward from center.
        """
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))  # ≈ 2.39996...
        
        positions = []
        normals = []
        
        for i in range(num_points):
            # Generate latitude uniformly
            y = 1.0 - (2.0 * i) / (num_points - 1) if num_points > 1 else 0.0
            radius_at_y = np.sqrt(1.0 - y * y)
            
            # Generate longitude using golden angle
            theta = golden_angle * i
            
            # Convert to Cartesian coordinates and scale by distance
            x = np.cos(theta) * radius_at_y * distance
            z = np.sin(theta) * radius_at_y * distance
            y = y * distance
            
            position = (x, y, z)
            # Normal vector points outward (same as position direction)
            normal = (x / distance, y / distance, z / distance)
            
            positions.append(position)
            normals.append(normal)
        
        return positions, normals

    def _fibonacci_upper_hemisphere_sampling(self, num_points, distance):
        """Generate uniformly distributed points on the upper hemisphere."""
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))
        min_z_fraction = 0.5

        positions = []
        normals = []

        for i in range(num_points):
            # Keep cameras on the upper half of the upper hemisphere so views stay
            # elevated without changing the camera radius or focal settings.
            z01 = 1.0 - (i + 0.5) / num_points
            z = min_z_fraction + (1.0 - min_z_fraction) * z01
            radius_at_z = np.sqrt(max(0.0, 1.0 - z * z))
            theta = golden_angle * i

            x = np.cos(theta) * radius_at_z * distance
            y = np.sin(theta) * radius_at_z * distance
            z_world = z * distance

            position = (x, y, z_world)
            normal = (x / distance, y / distance, z_world / distance)

            positions.append(position)
            normals.append(normal)

        return positions, normals

    def _position_to_orientation(self, position, is_lidar=True):
        """Convert a position on the sphere to a sensor orientation pointing inward to the center.
        
        Args:
            position (tuple): (x, y, z) position of the sensor.
            is_lidar (bool): Whether to return orientation for LiDAR or camera.
            
        Returns:
            quat: Quaternion orientation.
        """
        # Direction pointing toward the center (opposite of position)
        pos_array = np.array(position)
        forward = -pos_array / (np.linalg.norm(pos_array) + 1e-6)  # Normalize
        
        # Compute pitch and yaw from forward direction
        # yaw: rotation around z-axis
        # pitch: rotation around y-axis (elevation angle)
        yaw = np.degrees(np.arctan2(forward[1], forward[0]))
        pitch = np.degrees(np.arcsin(-forward[2]))  # Negative because z points up
        roll = 0
        
        if is_lidar:
            orientation = quat_from_euler(yaw, pitch, roll)
        else:
            orientation = rot_utils.euler_angles_to_quats(np.array([roll, pitch, yaw]), degrees=True)
        
        return orientation

    def _random_rotation_matrix(self, rng):
        """Generate a random 3x3 rotation matrix from a uniformly sampled quaternion."""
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

    def _z_rotation_matrix(self, angle_rad):
        """Generate a rotation matrix about the world z-axis."""
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        return np.array(
            [
                [cos_a, -sin_a, 0.0],
                [sin_a, cos_a, 0.0],
                [0.0, 0.0, 1.0],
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
        """Generate uniformly distributed positions and orientations for sensors around the origin using Fibonacci sphere sampling.

        Note:
            Sensors are placed uniformly on a sphere and oriented to point toward the center.

        Args:
            num_sensors (int): Number of sensors to generate positions for.
            distance_lidar (float): Distance from the origin to place LiDAR sensors.
            distance_camera (float): Distance from the origin to place camera sensors.
            is_lidar (bool): Whether the sensors are LiDARs or cameras (affects orientation).
            include_bottom (bool): Whether to include a bottom sensor (only for LiDAR). Currently unused in Fibonacci method.
            
        Returns:
            sensor_configs (dict[tuple, tuple]): A dictionary of tuples containing position and orientation (Quat) for each sensor.
        """
        
        sensor_configs = dict()
        
        # Determine the distance based on sensor type
        distance = distance_lidar if is_lidar else distance_camera
        
        # LiDARs keep the full-sphere coverage, while RGB cameras stay on the
        # upper hemisphere to avoid strong upward-looking views.
        if is_lidar:
            positions, normals = self._fibonacci_sphere_sampling(num_sensors, distance)
        else:
            positions, normals = self._fibonacci_upper_hemisphere_sampling(num_sensors, distance)

        if randomize:
            rng = np.random.default_rng(rng_seed)
            if is_lidar:
                rot = self._random_rotation_matrix(rng)
            else:
                rot = self._z_rotation_matrix(float(rng.uniform(0.0, 2.0 * np.pi)))
            positions = [tuple((rot @ np.asarray(pos, dtype=np.float32)).tolist()) for pos in positions]
            normals = [tuple((rot @ np.asarray(normal, dtype=np.float32)).tolist()) for normal in normals]
        
        for i, (position, normal) in enumerate(zip(positions, normals)):
            orientation = self._position_to_orientation(position, is_lidar=is_lidar)
            sensor_configs[f"sensor_{i}"] = (position, orientation)

        return sensor_configs

    def create_lidars(self, configs, stage, parent_path="/World/sensors"):
        """Create LiDAR sensors in the simulation environment based on provided configurations.

        Args:
            configs (dict[tuple, tuple]): A list of tuples containing position and orientation (Quat) for each LiDAR sensor.

        Returns:
            render_products (list): A list of render products associated with the created LiDAR sensors.
        """

        lidars = []
        render_products = []
        annotators = []
        # stable_maps = []

        for name, (pos, quat) in configs.items():
            path = f"{parent_path}/{name}_Lidar"
            _, sensor = omni.kit.commands.execute(
                "IsaacSensorCreateRtxLidar",
                path=path,
                parent=None,
                config="OS0_REV7_128ch10hz2048res",
                translation=pos,
                orientation=quat,
                visualize=False,
                force_camera_prim=False,
            )
            # TODO: Customize LiDAR parameters as needed

            sensor_prim = stage.GetPrimAtPath(path)
            sensor_prim.GetAttribute("visibility").Set(UsdGeom.Tokens.invisible)
            # Shrink minimum range to reduce near-field blind spots (keep high-density OS0 config).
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
                print(f"[SensorBuilder][Warning] Failed to set min/max range for {path}: {exc}")

            # Render product resolution kept modest for performance.
            render_product = rep.create.render_product(sensor.GetPath(), resolution=(1024, 1024))
            annotator = rep.AnnotatorRegistry.get_annotator("IsaacCreateRTXLidarScanBuffer")
            annotator.initialize(
                outputDistance=True,
                outputAzimuth=True,
                outputIntensity=True,
                outputElevation=True,
                # outputMaterialId=True,
                # outputObjectId=True,
            )
            annotator.attach([render_product.path])
            # stable_map = rep.AnnotatorRegistry.get_annotator("StableIdMap")
            # stable_map.attach([render_product.path])
            render_products.append(render_product)
            lidars.append(sensor)
            annotators.append(annotator)
            print("[SensorBuilder] Created LiDAR sensor at:", path)
        
        # self.lidar_rp = list(zip(annotators, stable_maps, lidars))
        self.lidar_rp = list(zip(annotators, lidars))
        return None


    def create_cameras(self, configs, stage, parent_path="/World/sensors"):
        """Create camera sensors in the simulation environment based on provided configurations.

        Args:
            configs (dict[tuple, tuple]): A list of tuples containing position and orientation (Quat) for each camera sensor.
        
        Returns:
            render_products (list): A list of render products associated with the created camera sensors.
        """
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
            # Keep sensor camera prims out of the rendered scene so one view does
            # not accidentally capture other camera prims/gizmos.
            UsdGeom.Imageable(prim).MakeInvisible()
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
            # Record extrinsic/intrinsic for downstream export.
            
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
            extrinsics.append(np.array(xf, dtype=np.float32))
            intr = np.asarray(camera.get_intrinsics_matrix(), dtype=np.float32)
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
        """Fetch RGB image from camera with shape/empty-frame guards."""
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
        """Fetch a depth image from an Isaac camera using the best available API."""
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
        """Get the RGBA outputs from all created cameras.

        Returns:
            images (list): A list of RGBA images captured by each camera.
        """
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
            outputs.append(
                {
                    "index": idx,
                    "rgb": rgb,
                    "depth": depth,
                }
            )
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

    
    def get_lidar_outputs(self, stage, return_metadata=False):
        """Get the LiDAR scan data from all created LiDAR sensors.

        Returns:
            scans (list): A list of LiDAR scan data from each sensor.
        """
        scan_points = []
        scan_intensities = []
        # material_ids = []
        # object_ids = []
        # stable_maps = []
        # for annotator, stable_map, sensor in self.lidar_rp:
        for annotator, sensor in self.lidar_rp:
            data = annotator.get_data()
            # print(data)
            if data and len(data["data"]) > 0:
                points_local = np.array(data["data"])
                if points_local.ndim == 1:
                    size = points_local.size
                    if size == 0:
                        continue
                    if size % 3 == 0:
                        points_local = points_local.reshape((-1, 3))
                    elif size % 4 == 0:
                        points_local = points_local.reshape((-1, 4))[:, :3]
                    else:
                        print(f"[SensorBuilder][Warning] Unexpected LiDAR data shape for {sensor.GetPath()}: {points_local.shape}")
                        continue
                if points_local.shape[1] < 3:
                    print(f"[SensorBuilder][Warning] LiDAR data has fewer than 3 cols for {sensor.GetPath()}: {points_local.shape}")
                    continue

                intensity = np.array(data["intensity"])
                if intensity.ndim == 0 or intensity.size == 0:
                    print(f"[SensorBuilder][Warning] Empty intensity for {sensor.GetPath()}, dropping this scan")
                    continue
                if intensity.ndim > 1:
                    intensity = intensity.reshape(-1)

                if intensity.size != points_local.shape[0]:
                    min_len = min(intensity.size, points_local.shape[0])
                    points_local = points_local[:min_len]
                    intensity = intensity[:min_len]

                if points_local.shape[0] == 0 or intensity.size == 0:
                    print(f"[SensorBuilder][Warning] Empty LiDAR return after trimming for {sensor.GetPath()}")
                    continue

                lidar_prim = stage.GetPrimAtPath(sensor.GetPath())
                points_world = transform_local_to_world(points_local, lidar_prim)
                scan_points.append(points_world)
                scan_intensities.append(intensity)
                # if return_metadata:
                #     material_ids.append(np.array(data.get("materialId", [])))
                #     object_ids.append(np.array(data.get("objectId", [])))
                #     stable_maps.append(stable_map.get_data())
            
        if len(scan_points) != 0 and len(scan_intensities) != 0:
            scan_points = np.concatenate(scan_points, axis=0)
            scan_intensities = np.concatenate(scan_intensities, axis=0)
        else:
            scan_points = np.zeros((0, 3), dtype=np.float32)
            scan_intensities = np.zeros((0,), dtype=np.float32)
        # if return_metadata:
        #     if len(material_ids):
        #         material_ids = np.concatenate(material_ids, axis=0)
        #     else:
        #         material_ids = np.zeros((0,), dtype=np.uint8)
        #     if len(object_ids):
        #         object_ids = np.concatenate(object_ids, axis=0)
        #     else:
        #         object_ids = np.zeros((0,), dtype=np.uint8)
        #     stable_maps = [m for m in stable_maps if m is not None]
        #     return scan_points, scan_intensities, material_ids, object_ids, stable_maps

        return scan_points, scan_intensities
