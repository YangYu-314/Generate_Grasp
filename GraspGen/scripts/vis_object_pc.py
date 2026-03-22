import argparse
import sys
from pathlib import Path

import numpy as np
import omegaconf
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from grasp_gen.dataset.eval_utils import save_to_isaac_grasp_format
from grasp_gen.grasp_server import GraspGenSampler
from grasp_gen.utils.point_cloud_utils import point_cloud_outlier_removal


def build_manual_cfg(
    generator_checkpoint: str,
    discriminator_checkpoint: str,
    gripper_name: str,
    in_channels: int,
    num_grasps_per_object: int,
) -> omegaconf.DictConfig:
    """Build a minimal inference config without loading model YAML."""
    cfg_dict = {
        "data": {
            "gripper_name": gripper_name,
        },
        "eval": {
            "model_name": "diffusion-discriminator",
            "checkpoint": str(generator_checkpoint),
        },
        "diffusion": {
            "obs_backbone": "ptv3",
            "checkpoint_object_encoder_pretrained": None,
            "num_embed_dim": 256,
            "num_obs_dim": 512,
            "diffusion_embed_dim": 512,
            "image_size": 256,
            "num_diffusion_iters": 100,
            "num_diffusion_iters_eval": 100,
            "compositional_schedular": True,
            "loss_pointmatching": True,
            "loss_l1_pos": False,
            "loss_l1_rot": False,
            "grasp_repr": "r3_6d",
            "kappa": -1,
            "clip_sample": True,
            "beta_schedule": "squaredcos_cap_v2",
            "attention": "cat",
            "gripper_name": gripper_name,
            "pose_repr": "mlp",
            "num_grasps_per_object": int(num_grasps_per_object),
            "ptv3": {
                "grid_size": 0.01,
                "in_channels": int(in_channels),
            },
        },
        "discriminator": {
            "checkpoint": str(discriminator_checkpoint),
            "checkpoint_object_encoder_pretrained": None,
            "obs_backbone": "ptv3",
            "num_embed_dim": 256,
            "num_obs_dim": 512,
            "grasp_repr": "r3_6d",
            "pose_repr": "mlp",
            "topk_ratio": 0.75,
            "kappa": 1.0,
            "gripper_name": gripper_name,
            "ptv3": {
                "grid_size": 0.01,
                "in_channels": int(in_channels),
            },
        },
    }
    return omegaconf.OmegaConf.create(cfg_dict)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GraspGen inference and save results to Isaac grasp YAML format."
    )
    parser.add_argument("--point-cloud", type=str, required=True, help="Path to .npy point cloud")
    parser.add_argument("--generator-ckpt", type=str, required=True, help="Path to generator checkpoint")
    parser.add_argument("--discriminator-ckpt", type=str, required=True, help="Path to discriminator checkpoint")
    parser.add_argument("--gripper-name", type=str, required=True, help="Registered gripper name under config/grippers")
    parser.add_argument("--output-yaml", type=str, required=True, help="Output Isaac grasp YAML path")

    parser.add_argument("--in-channels", type=int, default=6, help="Model input channels: 3(xyz), 4(intensity), 6(physical)")
    parser.add_argument("--grasp-threshold", type=float, default=-1.0, help="Keep grasps with confidence >= threshold. Use -1 for no threshold")
    parser.add_argument("--num-grasps", type=int, default=200, help="Number of grasps generated each inference call")
    parser.add_argument("--save-topk", type=int, default=100, help="Final number of grasps to save by confidence; -1 saves all")
    parser.add_argument("--min-grasps", type=int, default=100, help="Minimum grasps to collect across retries")
    parser.add_argument("--max-tries", type=int, default=6, help="Maximum inference retries")

    parser.add_argument("--remove-outliers", action="store_true", help="Run outlier removal before inference (only used for C==3 point clouds)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    point_cloud_path = Path(args.point_cloud)
    if not point_cloud_path.is_file():
        raise FileNotFoundError(f"Point cloud file not found: {point_cloud_path}")

    generator_ckpt = Path(args.generator_ckpt)
    discriminator_ckpt = Path(args.discriminator_ckpt)
    if not generator_ckpt.is_file():
        raise FileNotFoundError(f"Generator checkpoint not found: {generator_ckpt}")
    if not discriminator_ckpt.is_file():
        raise FileNotFoundError(f"Discriminator checkpoint not found: {discriminator_ckpt}")

    pc = np.load(str(point_cloud_path))
    if pc.ndim != 2 or pc.shape[1] < 3:
        raise ValueError(f"Expected point cloud shape (N, C>=3), got {pc.shape}")

    if args.in_channels != pc.shape[1]:
        raise ValueError(
            f"in_channels mismatch: --in-channels={args.in_channels}, point cloud channels={pc.shape[1]}"
        )

    cfg = build_manual_cfg(
        generator_checkpoint=str(generator_ckpt),
        discriminator_checkpoint=str(discriminator_ckpt),
        gripper_name=args.gripper_name,
        in_channels=args.in_channels,
        num_grasps_per_object=args.num_grasps,
    )

    sampler = GraspGenSampler(cfg)

    pc_for_inference = pc
    should_remove_outliers = args.remove_outliers and pc.shape[1] == 3
    if should_remove_outliers:
        pc_filtered, _ = point_cloud_outlier_removal(torch.from_numpy(pc[:, :3]))
        pc_for_inference = pc_filtered.numpy()

    grasps, grasp_conf = GraspGenSampler.run_inference(
        pc_for_inference,
        sampler,
        grasp_threshold=args.grasp_threshold,
        num_grasps=args.num_grasps,
        topk_num_grasps=-1,
        min_grasps=args.min_grasps,
        max_tries=args.max_tries,
        remove_outliers=False,
    )

    if len(grasps) == 0:
        print("No grasps found. YAML not written.")
        return

    grasps_np = grasps.detach().cpu().numpy()
    conf_np = grasp_conf.detach().cpu().numpy()
    grasps_np[:, 3, 3] = 1.0

    if args.save_topk != -1 and len(conf_np) > args.save_topk:
        top_idx = np.argsort(conf_np)[::-1][: args.save_topk]
        grasps_np = grasps_np[top_idx]
        conf_np = conf_np[top_idx]

    output_yaml = Path(args.output_yaml)
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    save_to_isaac_grasp_format(grasps_np, conf_np, str(output_yaml))

    print(f"Saved {len(grasps_np)} grasps to {output_yaml}")
    print(f"Score range: {conf_np.min():.4f} ~ {conf_np.max():.4f}")


if __name__ == "__main__":
    main()
