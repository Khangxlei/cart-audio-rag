#!/bin/bash
#SBATCH -J cart_sense_eval
#SBATCH -p quick,short
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu-6-[01-20]
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o /home/kle6/cart/logs/05_sense_eval.out
#SBATCH -e /home/kle6/cart/logs/05_sense_eval.out
# Add SENSE to the evaluation once its embeddings exist (04_sense_embed.sbatch).
# Each step is skipped when its artifact already contains SENSE, so the job
# can be chained with --dependency=afterany like 03b_eval_resume.sbatch.
set -euo pipefail
source /home/kle6/cart/scripts/slurm/env.sh
M="${ASR_MODEL:-small.en}"
R=/home/kle6/cart/results

for c in clean snr5 snr0 snr-5; do
  [ -s runs/sense/$c.npz ] || { echo "missing runs/sense/$c.npz - run 04_sense_embed first"; exit 1; }
done

if [ -s "$R/sense_tuning.json" ]; then echo "SKIP  sense_tuning.json present"
else python scripts/09_tune_sense.py; fi

if python -c "import json,sys; sys.exit(0 if 'sense' in json.load(open('$R/retrieval.json')) else 1)"; then
  echo "SKIP  retrieval.json already has SENSE"
else
  python scripts/04_eval_retrieval.py --model "$M"
fi

python scripts/05_eval_qa.py --model "$M" --conditions clean snr0 snr-5 --max-queries 400 --judge --sense
python scripts/07_report.py
echo "SENSE EVAL COMPLETE"
