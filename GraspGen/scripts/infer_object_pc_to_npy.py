import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Make sure the project root (containing the `grasp_gen` package) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg  # noqa: E402


# ================== 默认配置（可直接在文件里改） ==================

# 不同模态对应的默认 YAML 配置
MODE_TO_DEFAULT_CONFIG = {
    "xyz": PROJECT_ROOT / "model" / "model_config_xyz.yaml",
    "intensity": PROJECT_ROOT / "model" / "model_config_intensity.yaml",
    "physics": PROJECT_ROOT / "model" / "model_config_physics.yaml",
}

# 不同模态对应的默认点云文件名模板（加在 "<idx>_" 后面）
MODE_TO_DEFAULT_PATTERN = {
    # xyz:       "<idx>_filtered_8096.npy"
    # intensity: "<idx>_intensity_filtered_8096.npy"
    # physics:   "<idx>_physical_filtered_8096.npy"
    "xyz": "filtered_8096.npy",
    "intensity": "intensity_filtered_8096.npy",
    "physics": "physical_filtered_8096.npy",
}

DEFAULT_MODE = "xyz"

# 默认一次推理生成的 grasp 数量，以及最终保留的 top-k
DEFAULT_NUM_GRASPS = 100
DEFAULT_TOPK_NUM_GRASPS = 50

# 阈值：如果为 -1.0，则只按 top-k 排序，不做阈值过滤
DEFAULT_GRASP_THRESHOLD = -1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run GraspGen inference on point-cloud .npy files and save "
            "grasp poses as .npy (4x4 matrices)."
        )
    )

    # 0) 模式选择：xyz / intensity / physics
    parser.add_argument(
        "--mode",
        type=str,
        default=DEFAULT_MODE,
        choices=list(MODE_TO_DEFAULT_CONFIG.keys()),
        help=(
            "Input modality: 'xyz', 'intensity', or 'physics'. "
            "Controls default YAML config and default input pattern."
        ),
    )

    # 1) 输入点云
    parser.add_argument(
        "--input_npy",
        type=str,
        default="",
        help="Path to a single .npy point cloud file (N, C>=3).",
    )
    
    parser.add_argument(
        "--input_root",
        type=str,
        default="",
        help=(
            "If set, recursively scan this directory for .npy files matching --pattern. "
            "Ignored when --input_npy is provided."
        ),
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="",
        help=(
            "Filename template AFTER '<idx>_'. "
            "For example, 'physical_filtered_8096.npy' will look for "
            "<input_root>/<idx>/<idx>_physical_filtered_8096.npy. "
            "If empty, a mode-specific default will be used."
        ),
    )

    parser.add_argument(
        "--start_idx",
        type=int,
        default=None,
        help=(
            "Optional start index (inclusive) for folder IDs. "
            "Used together with --end_idx to scan subfolders like <input_root>/<id>."
        ),
    )
    parser.add_argument(
        "--end_idx",
        type=int,
        default=None,
        help=(
            "Optional end index (inclusive) for folder IDs. "
            "If set together with --start_idx, only folders in this "
            "ID range are scanned; non-existent folders are skipped."
        ),
    )

    # 2) 输出
    parser.add_argument(
        "--output_root",
        type=str,
        default="",
        help=(
            "Root directory for saving grasps. If empty, results are saved "
            "next to the input .npy file."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output .npy files if they already exist.",
    )

    # 3) 模型 / checkpoint
    parser.add_argument(
        "--gripper_config",
        type=str,
        default="",
        help=(
            "Path to gripper/model config YAML. It usually contains "
            "eval.checkpoint & discriminator.checkpoint. "
            "If empty, a mode-specific default will be used."
        ),
    )
    parser.add_argument(
        "--gen_ckpt",
        type=str,
        default="",
        help=(
            "Optional override for generator .pth checkpoint. "
            "If empty, use the path specified in the YAML."
        ),
    )
    parser.add_argument(
        "--dis_ckpt",
        type=str,
        default="",
        help=(
            "Optional override for discriminator .pth checkpoint. "
            "If empty, use the path specified in the YAML."
        ),
    )

    # 4) 推理相关超参数
    parser.add_argument(
        "--num_grasps",
        type=int,
        default=DEFAULT_NUM_GRASPS,
        help="Number of grasps to sample per object in each try.",
    )
    parser.add_argument(
        "--topk_grasps",
        type=int,
        default=DEFAULT_TOPK_NUM_GRASPS,
        help=(
            "Number of top grasps to keep based on confidence. "
            "If <= 0, keep all returned grasps."
        ),
    )
    parser.add_argument(
        "--grasp_threshold",
        type=float,
        default=DEFAULT_GRASP_THRESHOLD,
        help=(
            "Grasp confidence threshold. If -1.0, only top-k is used "
            "without thresholding."
        ),
    )

    return parser.parse_args()


def _collect_input_files(args: argparse.Namespace) -> list[Path]:
    """Resolve which .npy files to process."""
    if args.input_npy:
        path = Path(args.input_npy)
        if not path.is_file():
            raise FileNotFoundError(f"input_npy not found: {path}")
        return [path]

    if not args.input_root:
        raise ValueError("Either --input_npy or --input_root must be provided.")

    root = Path(args.input_root)
    if not root.is_dir():
        raise NotADirectoryError(f"input_root is not a directory: {root}")

    files: list[Path] = []

    # 模式下的文件名模板，例如 "physical_filtered_8096.npy"
    suffix = args.pattern
    # 允许用户误传入 "*_xxx.npy" 形式，去掉前导 "*_"
    if suffix.startswith("*_"):
        suffix = suffix[2:]
    elif suffix.startswith("*"):
        suffix = suffix[1:]

    def add_file_for_idx(idx: int) -> None:
        folder = root / str(idx)
        if not folder.is_dir():
            return
        fname = f"{idx}_{suffix}"
        fpath = folder / fname
        if fpath.is_file():
            files.append(fpath)

    # 如果提供了 start/end，下标就是显式给的
    if args.start_idx is not None and args.end_idx is not None:
        if args.start_idx > args.end_idx:
            raise ValueError(
                f"start_idx ({args.start_idx}) must be <= end_idx ({args.end_idx})"
            )
        for idx in range(args.start_idx, args.end_idx + 1):
            add_file_for_idx(idx)
    else:
        # 否则遍历 input_root 下面所有数字命名的子目录
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name.isdigit():
                add_file_for_idx(int(child.name))

    if not files:
        raise FileNotFoundError(
            f"No .npy files found under {root} matching pattern '{args.pattern}' "
            f"(start_idx={args.start_idx}, end_idx={args.end_idx})."
        )
    return files


def _build_output_paths(
    input_file: Path,
    args: argparse.Namespace,
    root_for_rel: Path | None,
) -> tuple[Path, Path]:
    """Given an input .npy and arguments, decide where to save outputs."""
    if args.output_root:
        output_root = Path(args.output_root)
        if root_for_rel is not None and input_file.is_relative_to(root_for_rel):
            rel_dir = input_file.parent.relative_to(root_for_rel)
            out_dir = output_root / rel_dir
        else:
            out_dir = output_root
    else:
        out_dir = input_file.parent

    out_dir.mkdir(parents=True, exist_ok=True)

    stem = input_file.stem
    # Optionally strip common suffix like "_*_filtered_8096" from stem
    base_stem = stem
    for suffix in [
        "_physical_filtered_8096",
        "_intensity_filtered_8096",
        "_xyz_filtered_8096",
        "_filtered_8096",
    ]:
        if stem.endswith(suffix):
            base_stem = stem[: -len(suffix)]
            break

    # Single combined file storing both grasps and scores
    combined_path = out_dir / f"{base_stem}_grasps.npz"
    return combined_path


def _run_inference_on_pc(
    pc: np.ndarray,
    sampler: GraspGenSampler,
    num_grasps: int,
    topk_grasps: int,
    grasp_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run GraspGen inference on a single point cloud."""
    if pc.ndim != 2 or pc.shape[1] < 3:
        raise ValueError(
            f"Expected point cloud of shape (N, C>=3), but got {pc.shape}"
        )

    grasps, grasp_conf = GraspGenSampler.run_inference(
        pc,
        sampler,
        grasp_threshold=grasp_threshold,
        num_grasps=num_grasps,
        topk_num_grasps=topk_grasps if topk_grasps > 0 else -1,
        remove_outliers=False,
    )

    if grasps.numel() == 0:
        return np.zeros((0, 4, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    grasps_np = grasps.detach().cpu().numpy().astype(np.float32)
    grasp_conf_np = grasp_conf.detach().cpu().numpy().astype(np.float32)
    return grasps_np, grasp_conf_np


def main() -> None:
    args = parse_args()

    # 如果用户没有显式指定 pattern，则根据 mode 选择默认命名模式
    if not args.pattern:
        args.pattern = MODE_TO_DEFAULT_PATTERN[args.mode]

    # Collect all input .npy files
    input_files = _collect_input_files(args)
    root_for_rel: Path | None = Path(args.input_root) if args.input_root else None

    # Load config and model once
    if args.gripper_config:
        gripper_config_path = Path(args.gripper_config)
    else:
        gripper_config_path = MODE_TO_DEFAULT_CONFIG[args.mode]

    if not gripper_config_path.is_file():
        raise FileNotFoundError(f"Gripper config not found: {gripper_config_path}")

    cfg = load_grasp_cfg(str(gripper_config_path))

    # Optionally override ckpt paths
    if args.gen_ckpt:
        cfg.eval.checkpoint = args.gen_ckpt
    if args.dis_ckpt:
        cfg.discriminator.checkpoint = args.dis_ckpt

    sampler = GraspGenSampler(cfg)

    print(f"Loaded model from config: {gripper_config_path}")
    if args.gen_ckpt:
        print(f"  Using generator checkpoint override: {args.gen_ckpt}")
    else:
        print(f"  Generator checkpoint: {cfg.eval.checkpoint}")
    if args.dis_ckpt:
        print(f"  Using discriminator checkpoint override: {args.dis_ckpt}")
    else:
        print(f"  Discriminator checkpoint: {cfg.discriminator.checkpoint}")

    # Process each input file
    for idx, npy_path in enumerate(input_files):
        print(f"[{idx+1}/{len(input_files)}] Processing {npy_path}")

        out_path = _build_output_paths(
            npy_path, args, root_for_rel=root_for_rel
        )

        if (
            not args.overwrite
            and out_path.exists()
        ):
            print(f"  Skipping (output already exists): {out_path}")
            continue

        pc = np.load(npy_path)

        grasps_np, grasp_conf_np = _run_inference_on_pc(
            pc,
            sampler,
            num_grasps=args.num_grasps,
            topk_grasps=args.topk_grasps,
            grasp_threshold=args.grasp_threshold,
        )

        # Save as a single .npz file with both arrays
        np.savez(out_path, grasps=grasps_np, scores=grasp_conf_np)

        print(
            f"  Saved {grasps_np.shape[0]} grasps to:\n"
            f"    {out_path}"
        )


if __name__ == "__main__":
    # Disable gradient computation globally for safety
    # torch.set_grad_enabled(False)
    # main()
    import numpy as np

    path = "/cluster/scratch/yangyu1/dataset_merged_full/0/0_grasps.npz"  # 换成你的 npz
    data = np.load(path)
    grasps = data["grasps"]   # shape: (K, 4, 4)
    scores = data["scores"]   # shape: (K,)

    print("grasps shape:", grasps.shape)
    print("scores shape:", scores.shape)

    # 判断是否所有 pose 都和第一个完全一样
    all_same = np.allclose(grasps, grasps[0])
    print("All poses identical?", all_same)

    # 看一下前几个 pose 的平移部分
    for i in range(min(5, grasps.shape[0])):
        print(f"pose {i} translation:", grasps[i, :3, 3])
