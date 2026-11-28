#!/bin/bash
# Model SHARED across elements (target = input): one task per held-out sample,
# trained on all 4 targets, then scored next to the per-element models.
#   sbatch phase2_ml/farmshare_shared_array.sbatch
#SBATCH --job-name=xrf-shared
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --array=0-2
#SBATCH --output=phase2_ml/logs/xrf-shared_%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
SAMPLES=(UA1_P1 UB1_P1 FP1_P1); S=${SAMPLES[$SLURM_ARRAY_TASK_ID]}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source ~/xrf-ml/bin/activate
mkdir -p outputs/eval_parts_shared
python scripts/14_train_planner.py --shared --samples $S --steps ${STEPS:-6000} --device cpu
python scripts/15_evaluate_planner.py --samples $S --out outputs/eval_parts_shared/$S.csv
