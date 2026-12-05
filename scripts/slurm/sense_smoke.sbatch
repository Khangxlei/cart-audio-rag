#!/bin/bash
#SBATCH -J sense_smoke
#SBATCH -p quick,short
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu-6-[01-20]
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o /home/kle6/cart/logs/sense_smoke.out
#SBATCH -e /home/kle6/cart/logs/sense_smoke.out
set -euo pipefail
source /home/kle6/cart/scripts/slurm/env.sh
python scripts/sense_smoke.py 60
