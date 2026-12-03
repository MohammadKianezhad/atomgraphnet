#!/bin/bash
# Reference MD as an array job: each task runs every N-th load case.
# Run task 0 alone first if the relaxed cell (data/md/relaxed.restart) does not exist yet.
#SBATCH --job-name=agn-md
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --output=logs/md_%A_%a.out
# Add --account and --partition for your cluster.

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
atomgraphnet simulate --task "$SLURM_ARRAY_TASK_ID" --num-tasks "$SLURM_ARRAY_TASK_COUNT"
