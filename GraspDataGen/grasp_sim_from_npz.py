#!/usr/bin/env python3
"""
Run a single grasp simulation from NPZ results.

This script:
- Loads grasps from `grasp/vis_object_pc_results_physics.npz`
- Picks the first grasp with confidence == 1.0 (or the max-confidence grasp if none)
- Runs a physics grasp simulation similar to `grasp_sim.py`
- Always enables visualization (headed Isaac Lab)

Configuration is via the UPPERCASE constants below; no CLI args.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


# ===================== CONFIGURATION =====================

# Path to the NPZ produced by vis_object_pc.py
NPZ_PATH = "grasp/vis_object_pc_results_physics.npz"

# Object and gripper USD files (relative to GraspDataGen root or absolute)
# 物体：由你的 grasp 管线导出的 USD
OBJECT_USD_PATH = "grasp/0.usd"
# 夹爪：Franka Panda
GRIPPER_USD_PATH = "bots/franka_panda.usd"

# Isaac/physics settings
DEVICE = "cuda:0"          # e.g. "cuda:0" or "cpu"
FORCE_HEADED = True        # True to open Isaac Lab window
MAX_NUM_ENVS = 1           # We only simulate a single grasp

# Grasp selection settings
TARGET_CONFIDENCE = 1.0
CONFIDENCE_ATOL = 1e-4     # tolerance for treating confidence as 1.0


# ===================== PATH SETUP =====================

THIS_FILE = Path(__file__).resolve()
GRASPDATAGEN_ROOT = THIS_FILE.parent
SCRIPTS_ROOT = GRASPDATAGEN_ROOT / "scripts"

if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))


# Import GraspDataGen internals after adjusting sys.path
from graspgen.grasp_sim import (  # type: ignore[attr-defined]
    GraspingSimulation,
    GraspSimBuffer,
    default_env_spacing,
    default_fps,
    default_force_magnitude,
    default_initial_grasp_duration,
    default_tug_sequences,
)
from graspgen.object import (  # type: ignore[attr-defined]
    ObjectConfig,
    default_object_scale,
)
from graspgen.gripper import (  # type: ignore[attr-defined]
    GripperConfig,
    create_gripper,
    default_finger_colliders,
    default_base_frame,
    default_bite,
    default_pinch_width_resolution,
    default_open_configuration,
)


# ===================== SMALL UTILS =====================

def _resolve_path(path_str: str) -> str:
    """Resolve a path relative to the GraspDataGen root if not absolute."""
    p = Path(path_str)
    if not p.is_absolute():
        p = GRASPDATAGEN_ROOT / p
    return str(p)


def matrix_to_quaternion(mat4: np.ndarray) -> np.ndarray:
    """Convert a 4x4 homogeneous matrix to (x, y, z, qx, qy, qz, qw) quaternion format.

    Returns:
        np.ndarray of shape (7,) with [tx, ty, tz, qx, qy, qz, qw]
    """
    if mat4.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got {mat4.shape}")

    R = mat4[:3, :3].astype(np.float64)
    t = mat4[:3, 3].astype(np.float64)

    trace = np.trace(R)
    if trace > 0.0:
        S = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S

    quat = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm == 0.0:
        raise ValueError("Quaternion has zero norm; input rotation may be invalid")
    quat /= norm

    result = np.zeros(7, dtype=np.float32)
    result[:3] = t.astype(np.float32)
    result[3:] = quat.astype(np.float32)
    return result


def load_first_good_grasp(npz_path: str) -> np.ndarray:
    """Load one grasp from NPZ.

    - If `grasp_conf` exists, pick the first confidence ≈ TARGET_CONFIDENCE
      (otherwise the max-confidence grasp).
    - If there is no confidence array, simply take the first grasp.
    """
    npz_path = _resolve_path(npz_path)
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)

    # Find a matrix array: support a few common key names
    candidate_keys = ["grasps", "T", "transforms", "poses"]
    grasps = None
    for key in candidate_keys:
        if key in data:
            grasps = data[key]
            print(f"[grasp_sim_from_npz] Using grasps from key '{key}' with shape {grasps.shape}")
            break
    if grasps is None:
        raise KeyError(
            f"NPZ must contain one of {candidate_keys}, "
            f"but keys are: {list(data.files)}"
        )

    if grasps.ndim != 3 or grasps.shape[1:] != (4, 4):
        raise ValueError(f"grasp array must have shape (N, 4, 4), got {grasps.shape}")

    # If we have confidences, follow the TARGET_CONFIDENCE logic
    if "grasp_conf" in data:
        grasp_conf = data["grasp_conf"]
        if grasp_conf.shape[0] != grasps.shape[0]:
            raise ValueError("grasp_conf and grasps must have the same length")

        mask = np.isclose(grasp_conf, TARGET_CONFIDENCE, atol=CONFIDENCE_ATOL)
        indices = np.nonzero(mask)[0]

        if len(indices) == 0:
            best_idx = int(np.argmax(grasp_conf))
            print(
                f"[grasp_sim_from_npz] No grasp with confidence≈{TARGET_CONFIDENCE}; "
                f"using index {best_idx} with confidence={float(grasp_conf[best_idx]):.3f}"
            )
            idx = best_idx
        else:
            idx = int(indices[0])
            print(
                f"[grasp_sim_from_npz] Using first grasp with confidence≈{TARGET_CONFIDENCE}: "
                f"index={idx}, confidence={float(grasp_conf[idx]):.3f}"
            )
    else:
        # No confidence available: just use the first grasp
        idx = 0
        print("[grasp_sim_from_npz] No 'grasp_conf' in NPZ; using grasps[0].")

    T = grasps[idx]
    return matrix_to_quaternion(T)  # (7,) [t, q]


def build_simulation() -> tuple[GraspingSimulation, "Gripper"]:  # type: ignore[name-defined]
    """Construct a minimal GraspingSimulation instance and loaded gripper."""
    # Resolve paths
    obj_path = _resolve_path(OBJECT_USD_PATH)
    grip_path = _resolve_path(GRIPPER_USD_PATH)

    # Load or create gripper from USD + cached NPZ
    gripper_cfg = GripperConfig(
        gripper_file=grip_path,
        finger_colliders=list(default_finger_colliders),
        base_frame=default_base_frame,
        bite=default_bite,
        pinch_width_resolution=default_pinch_width_resolution,
        open_configuration=default_open_configuration,
        device=DEVICE,
    )

    gripper = create_gripper(
        gripper_cfg,
        headless=not FORCE_HEADED,
        force_headed=FORCE_HEADED,
        wait_for_debugger_attach=False,
        save_gripper=True,
    )
    if gripper is None:
        raise RuntimeError(f"Failed to load/create gripper from {grip_path}")

    # Simple object config (USD already exists, so no conversion needed)
    object_cfg = ObjectConfig.from_file(obj_path, scale=default_object_scale)

    # Manually construct a GraspingSimulation instance without going through CLI
    sim = GraspingSimulation.__new__(GraspingSimulation)
    sim.config = SimpleNamespace(
        max_num_envs=MAX_NUM_ENVS,
        max_num_grasps=0,
        env_spacing=default_env_spacing,
        fps=default_fps,
        force_magnitude=default_force_magnitude,
        initial_grasp_duration=default_initial_grasp_duration,
        tug_sequences=default_tug_sequences,
        start_with_pregrasp_cspace_position=True,
        open_limit="upper",
        disable_sim=False,
        record_pvd=False,
        debug_single_index=0,
        output_failed_grasp_locations=False,
        flip_input_grasps=False,
        enable_ccd=True,
        device=DEVICE,
    )
    sim.force_headed = FORCE_HEADED
    sim.wait_for_debugger_attach = False
    sim._simulation_app = None
    sim._kit_major_version = None

    # Fill the fields that run_grasp_sim expects
    sim.object_config = object_cfg
    sim.gripper_file = grip_path
    sim.finger_colliders = list(default_finger_colliders)
    sim.cspace_joint_names = list(gripper.joint_names)
    sim.driven_joints = list(gripper.driven_joints)
    sim.cspace_joint_indices = None
    sim.bite_body_idx = gripper.finger_indices[0]
    sim.bite_point = gripper.bite_point
    sim.tug_sequences = list(default_tug_sequences)
    sim.usd_path = sim.get_usd_path(sim.object_config.object_file)

    return sim, gripper


def run_single_grasp_sim():
    """Run the simulation for a single grasp from the NPZ file."""
    # 1) Select grasp from NPZ
    grasp_vec7 = load_first_good_grasp(NPZ_PATH)  # [t, q]

    # 2) Build simulation and gripper
    sim, gripper = build_simulation()

    # 3) Build GraspSimBuffer for a single grasp
    num_joints = len(gripper.joint_names)
    # Use the most closed configuration (last column) for a firm grasp
    joint_cspace = gripper.joint_cspace_pos.numpy()[:, -1].astype(np.float32)
    cspace_positions = joint_cspace.reshape(1, num_joints)

    grasps_np = grasp_vec7.reshape(1, 7).astype(np.float32)

    # Use the nominal bite point for all grasps
    if isinstance(gripper.bite_point, (list, tuple, np.ndarray)):
        bite = np.array(gripper.bite_point, dtype=np.float32)
    else:
        # Fallback in the unlikely case it's stored differently
        bite = np.array([0.0, 0.0, float(gripper.bite_point)], dtype=np.float32)
    bite_points = bite.reshape(1, 3)

    buff = GraspSimBuffer(
        grasps=grasps_np,
        cspace_positions=cspace_positions,
        bite_points=bite_points,
        device=sim.config.device,
    )

    # 4) Run simulation for this single grasp
    print("[grasp_sim_from_npz] Starting simulation...")
    sim.run_grasp_sim(start_idx=0, num_envs=1, buff=buff, batch_count=1, total_batches=1)

    # 5) Report result
    is_success = bool(buff.is_success.numpy()[0])
    print(f"[grasp_sim_from_npz] Simulation finished. Success={is_success}")


def main():
    run_single_grasp_sim()


if __name__ == "__main__":
    main()
