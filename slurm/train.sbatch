#!/bin/bash
# Data-parallel training on the GPUs of one node.
#SBATCH --job-name=agn-train
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/train_%j.out
# Add --account and --partition for your cluster.

torchrun --standalone --nproc_per_node="${SLURM_GPUS_ON_NODE:-4}" -m atomgraphnet train --config configs/default.yaml "$@"
