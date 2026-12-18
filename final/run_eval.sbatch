#!/bin/bash
#SBATCH -J clp_final_eval
#SBATCH -p cpu

#SBATCH -c 8
#SBATCH --mem 32G
#SBATCH -t 2:00:00
#SBATCH -o logs/final_eval_%j.txt
# f02-f03 only (after f01 targets.csv exist)
source ~/miniconda3/etc/profile.d/conda.sh
cd "${SLURM_SUBMIT_DIR:-.}"
conda activate ml
set -euo pipefail
echo "===== f02 $(date)"; python -u f02_evaluate.py
echo "===== f03 $(date)"; python -u f03_tracker2021.py
echo "===== done $(date)"
