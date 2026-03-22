#!/usr/bin/env python3

# Simplified entry point to run grasp validation on a YAML file
# while overriding the object USD path from the command line.

import argparse
from typing import Optional, Tuple

from grasp_sim import (  # type: ignore[import]
    GraspingSimulation,
    GraspingSimulationConfig,
    default_max_num_envs,
    default_max_num_grasps,
    default_env_spacing,
    default_fps,
    default_force_magnitude,
    default_initial_grasp_duration,
    default_tug_sequences,
    default_start_with_pregrasp_cspace_position,
    default_open_limit,
    default_disable_sim,
    default_record_pvd,
    default_debug_single_index,
    default_output_failed_grasp_locations,
    default_flip_input_grasps,
    default_enable_ccd,
)
from object import ObjectConfig  # type: ignore[import]
from graspgen_utils import (  # type: ignore[import]
    print_green,
    print_yellow,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate grasps from an Isaac Grasp YAML file using a user-specified "
            "object USD path (minimal interface wrapping grasp_sim)."
        )
    )

    parser.add_argument(
        "--grasp_file",
        type=str,
        required=True,
        help="Path to Isaac Grasp YAML produced by grasp_guess/grasp_sim.",
    )
    parser.add_argument(
        "--object_usd",
        type=str,
        required=True,
        help="Path to the object USD file to use for simulation (overrides YAML object_file).",
    )
    parser.add_argument(
        "--save_to_folder",
        type=str,
        default=None,
        help=(
            "Optional folder to save the validated grasp YAML. "
            "If not set, results are not written to disk."
        ),
    )
    parser.add_argument(
        "--file_name_prefix",
        type=str,
        default="",
        help="Optional prefix for the output YAML filename.",
    )

    return parser


class _GraspFileArgs:
    """Minimal shim providing the attributes used by load_grasp_file / ObjectConfig."""

    def __init__(self, object_usd: str, object_scale: float = 1.0) -> None:
        # Object-related fields (override YAML object_file)
        self.object_file = object_usd
        self.object_scale = object_scale

        # Defaults aligned with object.ObjectConfig / grasp_sim expectations
        self.obj2usd_use_existing_usd = ObjectConfig().obj2usd_use_existing_usd
        self.obj2usd_collision_approximation = ObjectConfig().obj2usd_collision_approximation
        self.obj2usd_friction = ObjectConfig().obj2usd_friction

        # Gripper-related fields: None/empty so YAML values take precedence
        self.gripper_file = None
        self.finger_colliders = None
        self.open_limit = default_open_limit

        # Fallback for cspace when YAML lacks entries (not commonly needed here)
        self.grasp_file_cspace_position = "{}"


def run_grasp_sim_compare(
    grasp_file: str,
    object_usd: str,
    save_to_folder: Optional[str],
    file_name_prefix: str,
) -> Tuple[Optional[dict], Optional[str]]:
    """Core function: run validation and optionally write out a new YAML."""

    grasp_file_args = _GraspFileArgs(object_usd=object_usd, object_scale=1.0)

    config = GraspingSimulationConfig(
        max_num_envs=default_max_num_envs,
        env_spacing=default_env_spacing,
        fps=default_fps,
        force_magnitude=default_force_magnitude,
        initial_grasp_duration=default_initial_grasp_duration,
        tug_sequences=default_tug_sequences,
        start_with_pregrasp_cspace_position=default_start_with_pregrasp_cspace_position,
        open_limit=default_open_limit,
        disable_sim=default_disable_sim,
        record_pvd=default_record_pvd,
        debug_single_index=default_debug_single_index,
        output_failed_grasp_locations=default_output_failed_grasp_locations,
        flip_input_grasps=default_flip_input_grasps,
        enable_ccd=default_enable_ccd,
        device="cuda:0",
        max_num_grasps=default_max_num_grasps,
        grasp_file=grasp_file,
        grasp_guess_buffer=None,
        grasp_file_args=grasp_file_args,
    )

    sim = GraspingSimulation(config)

    grasp_sim_buffer = sim.validate_grasps()
    if grasp_sim_buffer is None:
        print_yellow("No grasps were validated; nothing to save.")
        return None, None

    # Keep both successful and failed grasps so the output
    # has the same number of entries as the input YAML, with
    # confidence marking the simulation result.
    isaac_grasp_data, output_file = sim.create_isaac_grasp_data(
        grasp_sim_buffer,
        save_successes=True,
        save_fails=True,
        save_to_folder=save_to_folder,
        file_name_prefix=file_name_prefix,
    )

    if output_file is not None:
        print_green(f"Validated grasps written to: {output_file}")

    return isaac_grasp_data, output_file


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    run_grasp_sim_compare(
        grasp_file=args.grasp_file,
        object_usd=args.object_usd,
        save_to_folder=args.save_to_folder,
        file_name_prefix=args.file_name_prefix,
    )


if __name__ == "__main__":
    main()
