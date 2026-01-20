#!/bin/bash
#SBATCH -J ct2rep_baseline
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=128GB
#SBATCH -t 24:00:00
#SBATCH --constraint=A100

module purge
module load slurm/current
module load cuda/11.8

source /software/anaconda3/2022.05-user/etc/profile.d/conda.sh
conda activate /scratch/sjaferia/conda-envs/torch-env

cd /gpfs/fs1/home/sjaferia/CTCRG
echo "Running on $(hostname)"

python CTCRG/main.py --epochs 20 --save_dir results/baseline_ct2rep/
