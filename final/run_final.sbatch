#!/bin/bash
#SBATCH -J clp_final
#SBATCH -p cpu

#SBATCH -c 16
#SBATCH --mem 64G
#SBATCH -t 6:00:00
#SBATCH -o logs/final_%j.txt
# Paper CLP, final consolidated analysis: f01 recompute vectors + heights, f02 all comparisons, f03 2021 tracker
# summary. Run from the final/ folder: mkdir -p logs && sbatch run_final.sbatch
source ~/miniconda3/etc/profile.d/conda.sh
cd "${SLURM_SUBMIT_DIR:-.}"
conda activate bufr
set -euo pipefail
echo "===== f01 $(date)"; python -u f01_build.py 16
set +u; conda activate ml; set -u
echo "===== f02 $(date)"; python -u f02_evaluate.py
echo "===== f03 $(date)"; python -u f03_tracker2021.py
echo "===== done $(date)"
