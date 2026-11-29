#!/bin/bash
# Shared model, extra seeds (seed 0 = farmshare_shared_array.sbatch): one task
# per (seed, held-out sample), each seed in its own model folder.
#   sbatch phase2_ml/farmshare_shared_seeds.sbatch
#SBATCH --job-name=xrf-seeds
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --array=0-8
#SBATCH --output=phase2_ml/logs/xrf-seeds_%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
SAMPLES=(UA1_P1 UB1_P1 FP1_P1)
SEED=$((SLURM_ARRAY_TASK_ID / 3 + 1)); S=${SAMPLES[$((SLURM_ARRAY_TASK_ID % 3))]}
M=phase2_ml/models/seed$SEED
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source ~/xrf-ml/bin/activate
mkdir -p outputs/eval_parts_seeds
echo "task $SLURM_ARRAY_TASK_ID: seed $SEED, $S"
python scripts/14_train_planner.py --shared --samples $S --seed $SEED --steps ${STEPS:-6000} --device cpu --out $M
python scripts/15_evaluate_planner.py --samples $S --models $M --out outputs/eval_parts_seeds/${S}_seed$SEED.csv
