#!/bin/bash
# CPU alternative to farmshare_train.sbatch: 12 independent tasks (3 held-out
# samples x 4 targets), ~1 h each. Merge outputs/eval_parts/*.csv afterwards.
#   sbatch phase2_ml/farmshare_cpu_array.sbatch
#SBATCH --job-name=xrf-cpu
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --array=0-11
#SBATCH --output=xrf-cpu_%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
SAMPLES=(UA1_P1 UB1_P1 FP1_P1); TARGETS=(Fe.Ka Zn.Ka Mn.Ka Cu.Ka)
S=${SAMPLES[$((SLURM_ARRAY_TASK_ID / 4))]}; T=${TARGETS[$((SLURM_ARRAY_TASK_ID % 4))]}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source ~/xrf-ml/bin/activate
mkdir -p outputs/eval_parts
echo "task $SLURM_ARRAY_TASK_ID: $S $T"
python scripts/14_train_planner.py --samples $S --targets $T --device cpu
python scripts/15_evaluate_planner.py --samples $S --targets $T --out outputs/eval_parts/${S}_${T}.csv
