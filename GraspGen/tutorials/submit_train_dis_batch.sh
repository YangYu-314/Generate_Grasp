#!/usr/bin/env bash

# Discriminator training mapped 1:1 to generator run order in submit_train_gen_batch.sh.
# Generator checkpoints root: /cluster/scratch/yangyu1/output/graspgen_train

sbatch ./tutorials/train_dis.sh ./yamls/train_dis_xyz_1.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138240/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_xyz_2.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138241/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_xyz_3.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138242/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_xyz_4.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138243/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_xyz_5.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138244/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_xyz_6.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138245/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_xyz_7.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138246/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_xyz_8.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138247/last.pth"

sbatch ./tutorials/train_dis.sh ./yamls/train_dis_intensity_1.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138248/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_intensity_2.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138251/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_intensity_3.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138252/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_intensity_4.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138253/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_intensity_5.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138254/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_intensity_6.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138255/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_intensity_7.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138256/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_intensity_8.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138257/last.pth"

sbatch ./tutorials/train_dis.sh ./yamls/train_dis_physics_1.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138258/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_physics_2.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138259/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_physics_3.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138260/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_physics_4.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138261/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_physics_5.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138262/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_physics_6.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138263/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_physics_7.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138264/last.pth"
sbatch ./tutorials/train_dis.sh ./yamls/train_dis_physics_8.yaml --generator-ckpt "/cluster/scratch/yangyu1/output/graspgen_train/graspgen_train_57138265/last.pth"
