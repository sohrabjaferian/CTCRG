#!/bin/bash
#SBATCH -J run_2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=100GB
#SBATCH -t 24:00:00
#SBATCH --constraint=A100

module purge
module load slurm/current
module load cuda/11.8

source /software/anaconda3/2022.05-user/etc/profile.d/conda.sh
conda activate /scratch/sjaferia/conda-envs/torch-env

cd /gpfs/fs1/home/sjaferia/CT2Rep
echo "Running on $(hostname)"

python CT2Rep/main.py

