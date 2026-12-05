#!/bin/bash
#SBATCH -J cart_sense
#SBATCH -p quick,short
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu-6-[01-20]
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -a 0-3
#SBATCH -o /home/kle6/cart/logs/04_sense_%a.out
#SBATCH -e /home/kle6/cart/logs/04_sense_%a.out
# SENSE passage embeddings, one array task per acoustic condition.
# Resumable (checkpoints every 200 passages), so a task that hits the 3 h wall
# is simply resubmitted.  --mem is ordinary: long passages use the chunked attention in
# cart/sense.py rather than a full T x T position tensor.
set -euo pipefail
source /home/kle6/cart/scripts/slurm/env.sh
CONDS=(clean snr5 snr0 snr-5)
COND=${CONDS[$SLURM_ARRAY_TASK_ID]}
echo "condition=$COND"
python scripts/08_sense_embed.py --conditions "$COND"
