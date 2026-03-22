import torch
import numpy as np
import trimesh
from pathlib import Path

from grasp_gen.robot import load_control_points_core, load_default_gripper_config


class GripperModel:
    def __init__(self, data_root_dir=None):
        """
        Minimal geometric model for the OnRobot RG6 gripper.

        For our current use (visualization and grasp depth), we only need a
        reasonable collision/visual mesh. Here we approximate the gripper as a
        simple box with width/depth taken from the YAML config.
        """
        gripper_config = load_default_gripper_config(Path(__file__).stem)
        width = float(gripper_config["width"])
        depth = float(gripper_config["depth"])
        thickness = depth * 0.25

        extents = (width, thickness, depth)
        self.mesh = trimesh.creation.box(extents=extents)

    def get_gripper_collision_mesh(self):
        return self.mesh

    def get_gripper_visual_mesh(self):
        return self.mesh


def load_control_points() -> torch.Tensor:
    """
    Load control points for the gripper (used for training / metrics).
    Returns a tensor of shape (4, N) where N is the number of control points.
    """
    gripper_config = load_default_gripper_config(Path(__file__).stem)
    control_points = load_control_points_core(gripper_config)
    control_points = np.vstack([control_points, np.zeros(3, dtype=np.float32)])
    control_points = np.hstack(
        [control_points, np.ones((control_points.shape[0], 1), dtype=np.float32)]
    )
    control_points = torch.from_numpy(control_points).float()
    return control_points.T


def load_control_points_for_visualization():
    """
    Control points used for meshcat line visualization.
    Follows the same pattern as the other parallel-jaw grippers:
    a simple polyline going through left jaw, center, right jaw.
    """
    gripper_config = load_default_gripper_config(Path(__file__).stem)
    control_points = load_control_points_core(gripper_config)

    mid_point = (control_points[0] + control_points[1]) / 2.0

    vis_points = [
        control_points[-2],
        control_points[0],
        mid_point,
        [0.0, 0.0, 0.0],
        mid_point,
        control_points[1],
        control_points[-1],
    ]
    return [vis_points]

