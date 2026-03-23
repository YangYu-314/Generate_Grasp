import json
import os

import omni
import omni.replicator.core as rep
from isaacsim.sensors.camera import Camera
from .utils import check_valid_quat, quat_from_euler, transform_local_to_world
import isaacsim.core.utils.numpy.rotations as rot_utils
import numpy as np
from pxr import UsdGeom, Usd, Sdf, Vt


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
    ):
        self.Num_LiDARs = num_lidars
        self.Num_Cameras = num_cameras
        self.distance_lidar = distance_lidar
        self.distance_camera = distance_camera
        self.include_bottom_lidar = include_bottom_lidar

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
                self.Camera_Positions = self.generate_random_position(num_cameras, distance_camera=self.distance_camera, is_lidar=False)
            
    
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

    def generate_random_position(self, num_sensors, distance_lidar=3.0, distance_camera=2.5, is_lidar=True, include_bottom=False):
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

        # For old-pipeline debugging, a 6-LiDAR setup uses fixed axis-aligned views
        # so we can rule out spherical sampling / orientation issues quickly.
        if is_lidar and num_sensors == 6:
            return self._axis_aligned_lidar_positions(distance)
        
        # Generate Fibonacci sphere sampling points
        positions, normals = self._fibonacci_sphere_sampling(num_sensors, distance)
        
        for i, (position, normal) in enumerate(zip(positions, normals)):
            orientation = self._position_to_orientation(position, is_lidar=is_lidar)
            sensor_configs[f"sensor_{i}"] = (position, orientation)

        return sensor_configs

    @staticmethod
    def _apply_lidar_json_config(sensor_prim, json_path):
        """Override an OmniLidar prim's emitter state and scan parameters from a JSON config file.

        This is used locally when Isaac Sim assets (USD references) are unavailable and the
        sensor was created as a default OmniLidar via the replicator API. It reads the bundled
        JSON, then directly writes the emitter state arrays and core scan parameters onto the prim,
        giving the same scan pattern as the full USD-referenced sensor.

        Args:
            sensor_prim: The OmniLidar Usd.Prim to configure.
            json_path: Absolute path to the JSON lidar config file.
        """
        try:
            with open(json_path) as f:
                cfg = json.load(f)
            profile = cfg["profile"]

            # --- Core scan parameters ---
            def _set(name, val, type_name):
                attr = sensor_prim.GetAttribute(name)
                if not attr or not attr.IsValid():
                    attr = sensor_prim.CreateAttribute(name, type_name)
                attr.Set(val)

            _set("omni:sensor:Core:scanType",        profile.get("scanType", "ROTARY").upper(), Sdf.ValueTypeNames.Token)
            _set("omni:sensor:Core:nearRangeM",      float(profile["nearRangeM"]),   Sdf.ValueTypeNames.Float)
            _set("omni:sensor:Core:farRangeM",       float(profile["farRangeM"]),    Sdf.ValueTypeNames.Float)
            _set("omni:sensor:Core:scanRateBaseHz",  int(profile["scanRateBaseHz"]), Sdf.ValueTypeNames.UInt)
            _set("omni:sensor:Core:reportRateBaseHz",int(profile["reportRateBaseHz"]),Sdf.ValueTypeNames.UInt)

            # --- Emitter states (one state per entry in JSON) ---
            for idx, state in enumerate(profile.get("emitterStates", [])):
                inst = f"s{idx + 1:03d}"  # s001, s002, …

                # Ensure the multi-apply API schema instance is registered on the prim
                sensor_prim.ApplyAPI("OmniSensorGenericLidarCoreEmitterStateAPI", inst)

                az  = state.get("azimuthDeg", [])
                el  = state.get("elevationDeg", [])
                ft  = state.get("fireTimeNs", [])

                prefix = f"omni:sensor:Core:emitterState:{inst}"
                _set(f"{prefix}:azimuthDeg",  Vt.FloatArray([float(v) for v in az]),  Sdf.ValueTypeNames.FloatArray)
                _set(f"{prefix}:elevationDeg",Vt.FloatArray([float(v) for v in el]),  Sdf.ValueTypeNames.FloatArray)
                _set(f"{prefix}:fireTimeNs",  Vt.UIntArray([int(v)   for v in ft]),   Sdf.ValueTypeNames.UIntArray)

            print(f"[SensorBuilder] Applied JSON config {os.path.basename(json_path)} to {sensor_prim.GetPath()}", flush=True)
        except Exception as exc:
            print(f"[SensorBuilder][Warning] Failed to apply JSON config {json_path}: {exc}", flush=True)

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
        per_frame_annotators = []
        # stable_maps = []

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

            # Fallback: assets are unavailable (local execution without downloaded Isaac Sim assets).
            # Create a default OmniLidar (no config/variant) via _call_replicator_api() which calls
            # rep.functional.create.omni_lidar(). Then immediately override its emitter state from the
            # bundled JSON, giving the full OS0 128-beam scan pattern without needing Nucleus/assets.
            if sensor is None:
                print(f"[SensorBuilder][Warning] OmniLidar creation failed for {path} "
                      f"(Isaac Sim assets likely missing). Falling back to default OmniLidar + JSON config.", flush=True)
                _, sensor = omni.kit.commands.execute(
                    "IsaacSensorCreateRtxLidar",
                    path=path,
                    parent=None,
                    translation=pos,
                    orientation=quat,
                    visualize=False,
                    force_camera_prim=False,
                )
                if sensor is not None:
                    # Locate the bundled JSON config shipped with isaacsim.sensors.rtx
                    import importlib.util
                    _spec = importlib.util.find_spec("isaacsim.sensors.rtx")
                    _pkg_dir = os.path.dirname(_spec.origin) if _spec else None
                    _json_path = None
                    if _pkg_dir:
                        # Walk up to the extension root: impl/ -> sensors/rtx/ -> isaacsim/ -> exts/...
                        _ext_root = os.path.normpath(os.path.join(_pkg_dir, "..", "..", ".."))
                        _json_path = os.path.join(
                            _ext_root, "data", "lidar_configs", "Ouster", "OS0",
                            "OS0_REV7_128ch10hz2048res.json",
                        )
                    if _json_path and os.path.isfile(_json_path):
                        sensor_prim_for_cfg = stage.GetPrimAtPath(sensor.GetPath())
                        self._apply_lidar_json_config(sensor_prim_for_cfg, _json_path)
                    else:
                        print(f"[SensorBuilder][Warning] Bundled OS0 JSON not found at {_json_path}; "
                              f"default emitter state will be used.", flush=True)

            if sensor is None:
                print(f"[SensorBuilder][Error] Both sensor creation paths failed for {path}. Skipping.", flush=True)
                continue

            # sensor.GetPath() is the actual sensor prim (OmniLidar child or Camera prim).
            # stage.GetPrimAtPath(path) may be the Xform wrapper when an asset reference is used,
            # so always derive the prim from the returned sensor object.
            sensor_prim = stage.GetPrimAtPath(sensor.GetPath())
            # Keep the LiDAR prim visible while debugging the old pipeline.
            sensor_prim.GetAttribute("visibility").Set(UsdGeom.Tokens.inherited)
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
                print(f"[SensorBuilder][Warning] Failed to set min/max range for {sensor.GetPath()}: {exc}")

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
            per_frame_annotator = rep.AnnotatorRegistry.get_annotator(
                "IsaacExtractRTXSensorPointCloudNoAccumulator"
            )
            per_frame_annotator.attach([render_product.path])
            # stable_map = rep.AnnotatorRegistry.get_annotator("StableIdMap")
            # stable_map.attach([render_product.path])
            render_products.append(render_product)
            lidars.append(sensor)
            annotators.append(annotator)
            per_frame_annotators.append(per_frame_annotator)
            print("[SensorBuilder] Created LiDAR sensor at:", path)
        
        # Keep render products alive on the builder while debugging the old pipeline.
        self.lidar_render_products = render_products
        # self.lidar_rp = list(zip(annotators, stable_maps, lidars))
        self.lidar_rp = list(zip(annotators, per_frame_annotators, lidars))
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
            # Record extrinsic/intrinsic for downstream export.
            
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
            extrinsics.append(np.array(xf, dtype=np.float32))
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
            print(f"[SensorBuilder] Created Isaac Camera at {path} with position: {pos}, orientation: {quat}")

        self.cameras = cameras
        self.camera_extrinsics = np.stack(extrinsics, axis=0) if extrinsics else np.zeros((0, 4, 4), dtype=np.float32)
        self.camera_intrinsics = np.stack(intrinsics, axis=0) if intrinsics else np.zeros((0, 3, 3), dtype=np.float32)
        return None


    def get_camera_outputs(self):
        """Get the RGBA outputs from all created cameras.

        Returns:
            images (list): A list of RGBA images captured by each camera.
        """
        images = []
        for camera in self.cameras:
            image = camera.get_rgba()[:, :, :3]
            images.append(image)

        return images

    def get_camera_transforms(self):
        """Return cached camera extrinsics and intrinsics."""
        return self.camera_extrinsics, self.camera_intrinsics

    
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
        """Get the LiDAR scan data from all created LiDAR sensors.

        Returns:
            scans (list): A list of LiDAR scan data from each sensor.
        """
        print("[Debug][SensorBuilder] Enter get_lidar_outputs()", flush=True)
        scan_points = []
        scan_intensities = []
        # material_ids = []
        # object_ids = []
        # stable_maps = []
        # for annotator, stable_map, sensor in self.lidar_rp:
        for annotator, per_frame_annotator, sensor in self.lidar_rp:
            sensor_path = sensor.GetPath()
            print(f"[Debug][SensorBuilder] {sensor_path}: before ScanBuffer get_data()", flush=True)
            data = annotator.get_data()
            print(f"[Debug][SensorBuilder] {sensor_path}: after ScanBuffer get_data()", flush=True)
            points_local, intensity = self._extract_lidar_points_and_intensity(
                data, sensor_path, "ScanBuffer"
            )

            print(f"[Debug][SensorBuilder] {sensor_path}: ScanBuffer points is None? {points_local is None}", flush=True)

            if points_local is None:
                print(f"[Debug][SensorBuilder] {sensor_path}: before NoAccumulator get_data()", flush=True)
                per_frame_data = per_frame_annotator.get_data()
                print(f"[Debug][SensorBuilder] {sensor_path}: after NoAccumulator get_data()", flush=True)
                points_local, intensity = self._extract_lidar_points_and_intensity(
                    per_frame_data, sensor_path, "NoAccumulator"
                )
                if points_local is not None:
                    scan_count = 0 if not data or data.get("data") is None else len(np.array(data.get("data")).reshape(-1))
                    print(
                        f"[SensorBuilder][Debug] ScanBuffer empty for {sensor_path}, falling back to NoAccumulator with {len(points_local)} points",
                        flush=True,
                    )

            if points_local is not None:
                lidar_prim = stage.GetPrimAtPath(sensor_path)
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
        print("[Debug][SensorBuilder] Leave get_lidar_outputs()", flush=True)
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
