#!/usr/bin/env python3

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import yaml


class EmptyGuessRoundError(RuntimeError):
    """Raised when grasp_guess exits via its known zero-success save bug."""


def make_parser():
    parser = argparse.ArgumentParser(
        description="Accumulate grasp guesses across rounds until target count is reached, then run simulation once."
    )
    parser.add_argument("--task-json", required=True, help="JSON mapping relative object path -> scale.")
    parser.add_argument("--object-root", required=True, help="Root directory for object assets.")
    parser.add_argument("--output-root", required=True, help="Root directory for guess/sim outputs.")
    parser.add_argument("--guess-script", required=True, help="Path to grasp_guess.py inside the container.")
    parser.add_argument("--sim-script", required=True, help="Path to grasp_sim.py inside the container.")
    parser.add_argument("--gripper-config", required=True, help="Named gripper configuration to use.")
    parser.add_argument("--target-grasps", type=int, default=2000, help="Target unique guess count.")
    parser.add_argument("--max-rounds", type=int, default=3, help="Maximum guess rounds per object.")
    parser.add_argument("--seed", type=int, default=42, help="Base seed for deterministic merging/sampling.")
    parser.add_argument("--num-grasps", type=int, default=2000, help="Per-round requested grasp count.")
    parser.add_argument("--max-num-envs", type=int, default=2000, help="Max envs for simulation.")
    parser.add_argument("--max-guess-tries", type=int, default=200, help="Max guess tries per round.")
    parser.add_argument("--guess-pos-tol", type=float, default=0.005, help="Position dedupe tolerance in meters.")
    parser.add_argument("--guess-orn-tol", type=float, default=1e-3, help="Quaternion dedupe tolerance.")
    parser.add_argument("--guess-cspace-tol", type=float, default=1e-4, help="Joint-space dedupe tolerance.")
    parser.add_argument("--use-acronym-grasp-guess", action="store_true", help="Use ACRONYM sampler.")
    parser.add_argument("--output-failed-grasp-locations", action="store_true", help="Forward to grasp_sim.")
    parser.add_argument("--keep-round-files", action="store_true", help="Keep per-round temporary outputs.")
    return parser


def log(message):
    print(message, flush=True)


def load_task_mapping(task_json_path):
    with open(task_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_yaml(path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def atomic_write_yaml(data, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=output_path.name + ".", suffix=".tmp", dir=str(output_path.parent))
    os.close(fd)
    tmp_file = Path(tmp_path)
    try:
        with tmp_file.open("w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
        os.replace(tmp_file, output_path)
    finally:
        if tmp_file.exists():
            tmp_file.unlink()


def count_grasps(yaml_data):
    if not yaml_data:
        return 0
    return len((yaml_data or {}).get("grasps", {}))


def iter_success_guesses(yaml_data):
    if not yaml_data:
        return
    for grasp in (yaml_data.get("grasps") or {}).values():
        if grasp.get("confidence", 1.0) != 0.0:
            yield grasp


def normalize_quaternion(quat_wxyz):
    norm = math.sqrt(sum(x * x for x in quat_wxyz))
    if norm == 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    q = [x / norm for x in quat_wxyz]
    # Canonicalize q and -q to the same representative.
    for value in q:
        if abs(value) > 1e-12:
            if value < 0.0:
                q = [-x for x in q]
            break
    return tuple(q)


def quantize(values, tol):
    if tol <= 0.0:
        return tuple(values)
    return tuple(int(round(float(v) / tol)) for v in values)


def grasp_dedupe_key(grasp, pos_tol, orn_tol, cspace_tol):
    pos_key = quantize(grasp["position"], pos_tol)
    orientation = grasp["orientation"]
    quat = normalize_quaternion(
        (
            float(orientation["w"]),
            float(orientation["xyz"][0]),
            float(orientation["xyz"][1]),
            float(orientation["xyz"][2]),
        )
    )
    orn_key = quantize(quat, orn_tol)
    cspace = grasp.get("cspace_position", {})
    cspace_key = tuple(
        (joint_name, int(round(float(value) / cspace_tol)))
        for joint_name, value in sorted(cspace.items())
    )
    return (pos_key, orn_key, cspace_key)


def build_guess_output_path(output_root, gripper_name, object_id):
    return Path(output_root) / "grasp_guess_data" / gripper_name / f"{object_id}.yaml"


def build_sim_output_path(output_root, gripper_name, object_id):
    return Path(output_root) / "datagen_sim_data" / gripper_name / f"{object_id}.yaml"


def render_merged_guess(template_data, grasps, seed, target_grasps):
    ordered_grasps = []
    for grasp in grasps:
        merged_candidate = deepcopy(grasp)
        merged_candidate["confidence"] = 1.0
        ordered_grasps.append(merged_candidate)
    if len(ordered_grasps) > target_grasps:
        rng = random.Random(seed)
        sampled_indices = sorted(rng.sample(range(len(ordered_grasps)), target_grasps))
        ordered_grasps = [ordered_grasps[i] for i in sampled_indices]

    out = {}
    if template_data:
        for key, value in template_data.items():
            if key != "grasps":
                out[key] = deepcopy(value)
    else:
        out["format"] = "isaac_grasp"
        out["format_version"] = "1.0"

    out["created_with"] = out.get("created_with", "grasp_guess")
    out["created_at"] = datetime.now().isoformat()
    out["accumulated_with"] = "guess_accumulator"
    out["accumulator_seed"] = seed
    out["unique_guess_count"] = len(ordered_grasps)

    grasps_dict = {}
    for index, grasp in enumerate(ordered_grasps):
        grasps_dict[f"grasp_{index}"] = grasp
    out["grasps"] = grasps_dict
    return out


def merge_guess_files(existing_path, round_path, target_grasps, seed, pos_tol, orn_tol, cspace_tol):
    existing_data = load_yaml(existing_path)
    round_data = load_yaml(round_path)
    if round_data is None:
        raise RuntimeError(f"Round guess file missing or unreadable: {round_path}")

    template_data = existing_data if existing_data else round_data
    unique = {}

    for source_data in (existing_data, round_data):
        if not source_data:
            continue
        for grasp in iter_success_guesses(source_data):
            key = grasp_dedupe_key(grasp, pos_tol, orn_tol, cspace_tol)
            if key not in unique:
                unique[key] = deepcopy(grasp)

    merged_data = render_merged_guess(template_data, list(unique.values()), seed, target_grasps)
    atomic_write_yaml(merged_data, existing_path)
    return len(merged_data["grasps"])


def derive_round_seed(base_seed, object_id, round_index):
    return base_seed + int(object_id) * 1009 + round_index * 9173


def run_subprocess(cmd, env, allow_empty_guess_error=False):
    log("[cmd] " + " ".join(cmd))
    script_path = Path(cmd[1]).resolve()
    # Keep the child scripts aligned with the original launch convention:
    # they expect relative asset paths like bots/franka_panda.usd to resolve
    # from the GraspDataGen repository root.
    child_cwd = script_path.parents[2]
    completed = subprocess.run(
        cmd,
        env=env,
        cwd=child_cwd,
        text=True,
        capture_output=True,
    )
    if completed.stdout:
        print(completed.stdout, end="", flush=True)
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr, flush=True)
    if completed.returncode != 0:
        combined_output = (completed.stdout or "") + "\n" + (completed.stderr or "")
        if allow_empty_guess_error and "AttributeError: 'NoneType' object has no attribute 'transforms'" in combined_output:
            raise EmptyGuessRoundError(
                "grasp_guess hit the known zero-success serialization bug; treating this round as empty."
            )
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {' '.join(cmd)}")


def run_guess_round(args, object_file, output_root, round_root, round_seed):
    env = os.environ.copy()
    env["GRASP_DATASET_DIR"] = str(round_root)
    cmd = [
        sys.executable,
        args.guess_script,
        "--gripper_config",
        args.gripper_config,
        "--object_file",
        object_file,
        "--object_scale",
        "1.0",
        "--num_grasps",
        str(args.num_grasps),
        "--max_guess_tries",
        str(args.max_guess_tries),
        "--seed",
        str(round_seed),
    ]
    if args.use_acronym_grasp_guess:
        cmd.append("--use_acronym_grasp_guess")
    run_subprocess(cmd, env, allow_empty_guess_error=True)


def run_sim(args, object_file, object_scale, final_guess_path, output_root):
    env = os.environ.copy()
    env["GRASP_DATASET_DIR"] = str(output_root)
    cmd = [
        sys.executable,
        args.sim_script,
        "--gripper_config",
        args.gripper_config,
        "--object_file",
        object_file,
        "--object_scale",
        str(object_scale),
        "--grasp_file",
        str(final_guess_path),
        "--max_num_envs",
        str(args.max_num_envs),
        "--max_num_grasps",
        str(args.target_grasps),
    ]
    if args.output_failed_grasp_locations:
        cmd.append("--output_failed_grasp_locations")
    run_subprocess(cmd, env)


def ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)


def process_object(args, gripper_name, relative_object_path, scale):
    object_id = Path(relative_object_path).stem
    object_file = str(Path(args.object_root) / relative_object_path)
    final_guess_path = build_guess_output_path(args.output_root, gripper_name, object_id)
    final_sim_path = build_sim_output_path(args.output_root, gripper_name, object_id)

    guess_data = load_yaml(final_guess_path)
    guess_count = sum(1 for _ in iter_success_guesses(guess_data))
    sim_count = count_grasps(load_yaml(final_sim_path))

    if guess_count >= args.target_grasps and sim_count >= args.target_grasps:
        log(f"[skip] {object_id}: guess={guess_count}, sim={sim_count}")
        return "complete"

    if guess_count < args.target_grasps:
        ensure_parent(final_guess_path)
        for round_index in range(1, args.max_rounds + 1):
            guess_data = load_yaml(final_guess_path)
            guess_count = sum(1 for _ in iter_success_guesses(guess_data))
            if guess_count >= args.target_grasps:
                break

            round_root = Path(args.output_root) / "_guess_accumulator_tmp" / gripper_name / object_id / f"round_{round_index:02d}"
            if round_root.exists():
                shutil.rmtree(round_root)
            round_root.mkdir(parents=True, exist_ok=True)

            round_seed = derive_round_seed(args.seed, object_id, round_index)
            log(f"[guess] {object_id}: round {round_index}/{args.max_rounds}, existing={guess_count}, seed={round_seed}")
            try:
                run_guess_round(args, object_file, args.output_root, round_root, round_seed)
            except EmptyGuessRoundError:
                log(f"[guess-empty] {object_id}: round {round_index} produced 0 valid guesses, continuing")
                if not args.keep_round_files:
                    shutil.rmtree(round_root, ignore_errors=True)
                continue

            round_guess_path = build_guess_output_path(round_root, gripper_name, object_id)
            merged_count = merge_guess_files(
                final_guess_path,
                round_guess_path,
                args.target_grasps,
                args.seed,
                args.guess_pos_tol,
                args.guess_orn_tol,
                args.guess_cspace_tol,
            )
            log(f"[merge] {object_id}: unique guesses now {merged_count}")

            if not args.keep_round_files:
                shutil.rmtree(round_root, ignore_errors=True)

            if merged_count >= args.target_grasps:
                break

        guess_data = load_yaml(final_guess_path)
        guess_count = sum(1 for _ in iter_success_guesses(guess_data))

    if guess_count < args.target_grasps:
        log(f"[partial] {object_id}: guess={guess_count} < target={args.target_grasps}, skipping sim")
        return "sampling_incomplete"

    sim_count = count_grasps(load_yaml(final_sim_path))
    if sim_count >= args.target_grasps:
        log(f"[skip-sim] {object_id}: sim already complete with {sim_count}")
        return "complete"

    ensure_parent(final_sim_path)
    log(f"[sim] {object_id}: running simulation on {final_guess_path}")
    run_sim(args, object_file, 1.0, final_guess_path, args.output_root)
    sim_count = count_grasps(load_yaml(final_sim_path))
    if sim_count >= args.target_grasps:
        log(f"[done] {object_id}: guess={guess_count}, sim={sim_count}")
        return "complete"

    log(f"[sim-incomplete] {object_id}: guess={guess_count}, sim={sim_count}")
    return "sim_incomplete"


def main():
    args = make_parser().parse_args()
    task_mapping = load_task_mapping(args.task_json)
    # The underlying guess/sim scripts derive their subfolder from the gripper
    # file basename selected by gripper_config. Keep our accumulator aligned
    # with that convention to avoid writing/reading different subfolders.
    gripper_name = args.gripper_config

    summary = {"complete": 0, "sampling_incomplete": 0, "sim_incomplete": 0}
    for relative_object_path, scale in task_mapping.items():
        status = process_object(args, gripper_name, relative_object_path, scale)
        summary[status] += 1

    log(
        "[summary] "
        + ", ".join(f"{key}={value}" for key, value in summary.items())
    )

    if summary["sampling_incomplete"] > 0 or summary["sim_incomplete"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
