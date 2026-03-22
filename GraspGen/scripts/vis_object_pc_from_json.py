import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import trimesh.transformations as tra
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from grasp_gen.utils.meshcat_utils import (
    create_visualizer,
    get_color_from_score,
    load_visualization_gripper_points,
    visualize_grasp,
    visualize_pointcloud,
)


# ================== 可配置超参数（手动修改） ==================

# 数据集 YAML 文件路径（单个物体）
YAML_PATH = "/cluster/scratch/yangyu1/dataset_grasp/gen_dataset_cleaned/0/0.yaml"

# 点云输入模式（与数据集文件名约定保持一致）
# - "xyz"       -> {object_id}_filtered_8096.npy
# - "intensity" -> {object_id}_intensity_filtered_8096.npy
# - "physical"  -> {object_id}_physical_filtered_8096.npy
INPUT_MODE = "xyz"

# 是否使用 MeshCat 实时可视化（需要 meshcat-server）
USE_MESHCAT = False

# 最多可视化多少个抓取
MAX_GRASPS = 50

# 结果保存路径（可选，为 None 时不保存）
SAVE_RESULTS_NPZ = "outputs/vis_object_pc_from_json_results_xyz.npz"
SAVE_FIG_PATH = "outputs/vis_object_pc_from_json_results_xyz.png"

# 可视化用的夹爪名称（需在 config/grippers 目录下已注册）
DEFAULT_GRIPPER_NAME = "onrobot_rg6"

# 可视化细节参数
POINT_SIZE = 0.0025
GRASP_LINEWIDTH = 0.6
PC_COLOR = [100, 149, 237]


def _infer_pc_path_from_yaml(yaml_path: Path) -> Path:
    object_id = yaml_path.stem
    parent = yaml_path.parent

    if INPUT_MODE == "xyz":
        filename = f"{object_id}_filtered_8096.npy"
    elif INPUT_MODE == "intensity":
        filename = f"{object_id}_intensity_filtered_8096.npy"
    elif INPUT_MODE == "physical":
        filename = f"{object_id}_physical_filtered_8096.npy"
    else:
        raise ValueError(f"Unknown INPUT_MODE: {INPUT_MODE}")

    pc_path = parent / filename
    if not pc_path.is_file():
        raise FileNotFoundError(f"Point cloud .npy not found: {pc_path}")
    return pc_path


def _load_pc_and_grasps(yaml_path: Path):
    """仅从 YAML + 点云 npy 中读取抓取和置信度，不再依赖 JSON。"""
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YAML not found: {yaml_path}")

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    # 点云仍然从同目录下推断得到
    pc = np.load(str(_infer_pc_path_from_yaml(yaml_path)))
    if pc.ndim != 2 or pc.shape[1] < 3:
        raise ValueError(f"Expected pc of shape (N, C>=3), got {pc.shape}")

    grasps_dict = data.get("grasps", {})
    if not isinstance(grasps_dict, dict) or len(grasps_dict) == 0:
        raise ValueError("No grasps found in YAML.")

    def _key_index(k: str) -> int:
        try:
            return int(k.split("_")[-1])
        except Exception:
            return 0

    # 仿照 GraspDataGen 的 isaac_grasp_format_to_transforms 实现：
    # 先构造平移矩阵和四元数矩阵，再做 p @ r 得到 4x4 变换
    sorted_items = [grasps_dict[k] for k in sorted(grasps_dict.keys(), key=_key_index)]

    positions = [
        tra.translation_matrix(g["position"]) for g in sorted_items
    ]
    rotations = [
        tra.quaternion_matrix([g["orientation"]["w"]] + g["orientation"]["xyz"])
        for g in sorted_items
    ]
    transforms = [p @ r for p, r in zip(positions, rotations)]

    confidences = [float(g.get("confidence", 0.0)) for g in sorted_items]
    grasps = np.asarray(transforms, dtype=np.float32)
    grasp_conf = np.asarray(confidences, dtype=np.float32)
    # 和 GraspDataGen 一样，用阈值区分成功 / 失败
    THRESHOLD = 0.8
    grasp_mask = grasp_conf > THRESHOLD

    # 尝试从 gripper_file 推断 gripper 名
    gripper_name_meta = None
    gripper_file = data.get("gripper_file", None)
    if isinstance(gripper_file, str):
        gripper_name_meta = Path(gripper_file).stem

    return pc, grasps, grasp_conf, grasp_mask, gripper_name_meta


def _select_topk_by_confidence(
    grasps: np.ndarray,
    grasp_conf: np.ndarray | None,
    grasp_mask: np.ndarray | None,
    k: int,
):
    """根据 confidence 选择前 k 个抓取（降序），并同步筛选 mask。"""
    if grasp_conf is None or k <= 0:
        return grasps, grasp_conf, grasp_mask

    num = grasp_conf.shape[0]
    if num <= k:
        return grasps, grasp_conf, grasp_mask

    indices = np.argsort(-grasp_conf)[:k]
    grasps_sel = grasps[indices]
    grasp_conf_sel = grasp_conf[indices]
    if grasp_mask is not None and grasp_mask.shape[0] == num:
        grasp_mask_sel = grasp_mask[indices]
    else:
        grasp_mask_sel = grasp_mask

    return grasps_sel, grasp_conf_sel, grasp_mask_sel


def _center_pc_and_grasps(pc: np.ndarray, grasps: np.ndarray):
    center = pc[:, :3].mean(axis=0)
    T_center = tra.translation_matrix(-center)
    pc_centered_xyz = tra.transform_points(pc[:, :3], T_center)
    pc_centered = pc.copy()
    pc_centered[:, :3] = pc_centered_xyz
    grasps_centered = np.array([T_center @ g for g in grasps])
    return pc_centered, grasps_centered


def _compute_grasp_colors(
    grasps: np.ndarray, grasp_conf: np.ndarray | None, grasp_mask: np.ndarray | None
) -> np.ndarray:
    num_grasps = grasps.shape[0]
    colors = np.zeros((num_grasps, 3), dtype=np.int32)
    if grasp_mask is not None and grasp_mask.shape[0] == num_grasps:
        # 深绿色表示成功抓取
        colors[grasp_mask] = np.array([0, 128, 0], dtype=np.int32)
        colors[~grasp_mask] = np.array([255, 0, 0], dtype=np.int32)
    else:
        colors[:] = np.array([255, 0, 0], dtype=np.int32)
    return colors


def _visualize_meshcat(
    pc: np.ndarray,
    grasps: np.ndarray,
    grasp_colors: np.ndarray,
    gripper_name: str,
    max_grasps: int,
):
    vis = create_visualizer()
    pc_color = np.array(PC_COLOR, dtype=np.int32)
    visualize_pointcloud(vis, "pc", pc[:, :3], pc_color, size=POINT_SIZE)

    if grasps.shape[0] > max_grasps:
        step = max(1, grasps.shape[0] // max_grasps)
    else:
        step = 1

    for idx, grasp_mat in enumerate(grasps[::step]):
        color = grasp_colors[::step][idx]
        visualize_grasp(
            vis,
            f"grasps/{idx:03d}/grasp",
            grasp_mat,
            color=color.tolist(),
            gripper_name=gripper_name,
            linewidth=GRASP_LINEWIDTH,
        )


def _save_static_figure(
    pc: np.ndarray,
    grasps: np.ndarray,
    grasp_colors: np.ndarray,
    gripper_name: str,
    save_path: Path,
    max_grasps: int,
):
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10, 10))

    # 定义多个视角：正视、侧视、俯视和一个斜视角
    views = [
        ("Front view", 20, -60),
        ("Side view", 20, 30),
        ("Top view", 90, -90),
        ("Isometric view", 35, 45),
    ]

    pc_color = np.array(PC_COLOR, dtype=np.float32) / 255.0
    gripper_ctrl_points = load_visualization_gripper_points(gripper_name)

    if grasps.shape[0] > max_grasps:
        step = max(1, grasps.shape[0] // max_grasps)
    else:
        step = 1

    grasps_vis = grasps[::step]
    colors_vis = grasp_colors[::step]

    for idx, (title, elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, idx, projection="3d")

        ax.scatter(
            pc[:, 0],
            pc[:, 1],
            pc[:, 2],
            s=1,
            c=pc_color[None, :],
            alpha=0.35,
        )

        for grasp_mat, color in zip(grasps_vis, colors_vis):
            rgb = (color.astype(np.float32) / 255.0).tolist()
            for ctrl in gripper_ctrl_points:
                pts = grasp_mat @ ctrl
                xs, ys, zs = pts[0, :], pts[1, :], pts[2, :]
                ax.plot(xs, ys, zs, color=rgb, linewidth=0.5, alpha=0.6)

        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=200)
    plt.close(fig)


def main():
    yaml_path = Path(YAML_PATH)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YAML not found: {yaml_path}")

    pc, grasps, grasp_conf, grasp_mask, meta_gripper_name = _load_pc_and_grasps(
        yaml_path
    )

    # 使用 confidence 选取排名靠前的抓取
    grasps, grasp_conf, grasp_mask = _select_topk_by_confidence(
        grasps, grasp_conf, grasp_mask, MAX_GRASPS
    )

    pc_centered, grasps_centered = _center_pc_and_grasps(pc, grasps)
    grasp_colors = _compute_grasp_colors(grasps_centered, grasp_conf, grasp_mask)

    gripper_name = DEFAULT_GRIPPER_NAME
    if meta_gripper_name is not None:
        # 优先尝试 YAML 中推断的 gripper 名称；若在 config/grippers 中没有注册，则回退到默认
        try:
            _ = load_visualization_gripper_points(meta_gripper_name)
            gripper_name = meta_gripper_name
            print(f"Using gripper from dataset: '{meta_gripper_name}'")
        except Exception as e:
            print(
                f"Dataset gripper '{meta_gripper_name}' not registered, "
                f"falling back to DEFAULT_GRIPPER_NAME='{DEFAULT_GRIPPER_NAME}'. "
                f"(error: {e})"
            )

    if USE_MESHCAT:
        _visualize_meshcat(
            pc_centered,
            grasps_centered,
            grasp_colors,
            gripper_name=gripper_name,
            max_grasps=MAX_GRASPS,
        )

    if SAVE_FIG_PATH is not None:
        _save_static_figure(
            pc_centered,
            grasps_centered,
            grasp_colors,
            gripper_name=gripper_name,
            save_path=Path(SAVE_FIG_PATH),
            max_grasps=MAX_GRASPS,
        )

    if SAVE_RESULTS_NPZ is not None:
        save_npz_path = Path(SAVE_RESULTS_NPZ)
        save_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(save_npz_path),
            pc=pc_centered,
            grasps=grasps_centered,
            grasp_colors=grasp_colors,
            grasp_mask=grasp_mask,
            grasp_conf=grasp_conf,
        )


if __name__ == "__main__":
    main()
