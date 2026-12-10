# SENSE speech retrieval on Spoken-SQuAD

This independent run evaluates retrieval for 4,021 held-out questions over 1,896 recordings. The [summary](summary.csv) and [protocol](protocol.json) describe the run. It uses the released SENSE weights without fine-tuning. It does not generate answers or validate the separate QA figures in the project report.

| Audio | Recall@1 | Recall@5 | Recall@10 | MRR@10 | 95% CI for MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0.7433 | 0.9314 | 0.9639 | 0.8248 | 0.8154–0.8343 | 0.8591 |
| +5 dB | 0.7354 | 0.9239 | 0.9632 | 0.8166 | 0.8069–0.8260 | 0.8525 |
| 0 dB | 0.6978 | 0.9008 | 0.9480 | 0.7841 | 0.7736–0.7947 | 0.8240 |
| −5 dB | 0.3949 | 0.6541 | 0.7483 | 0.5037 | 0.4911–0.5168 | 0.5622 |

## Check the saved rankings

From the repository root, with Python 3 and NumPy installed, run

```bash
python results/sense/verify.py
```

The script reads each question's ten ranked document IDs and scores from the JSONL files. It verifies the held-out IDs, consistent gold labels, score ordering, hit counts, metrics and bootstrap intervals against the CSV and per-condition JSON files. It runs offline on CPU. It cannot reconstruct speech embeddings or verify their quality from rankings alone.

## Reproduce retrieval

1. Open [sense_retrieval.ipynb](../../notebooks/sense_retrieval.ipynb) in a fresh Colab GPU runtime with PyTorch 2.6 or later and approximately 15 GB of free local disk.
2. Optionally enable `USE_DRIVE` to persist checkpoints. Run all cells in order. Keep the same run name to resume on the same storage.
3. Download the archive from the last cell and compare its summary with the table above. GPU and library differences can affect close rankings.

The notebook pins the [project revision](https://github.com/Khangxlei/cart-audio-rag/tree/2b5e99b2e4cd8ab20328e678261f216082bf3ef3), dataset and model revisions. It reproduces the project split (seed 13) and applies the CART noise function (seed 1) to each full recording. The question encoder is [BGE-M3](https://huggingface.co/BAAI/bge-m3). The [SENSE](https://huggingface.co/LIA-AvignonUniversity/SENSE) speech encoder processes 15-second windows, with the last window aligned to the end. Short clips retain their original length. This yields 8,696 windows per condition. Neither reference transcripts nor answer strings are inputs to the ranking model.

Each passage receives its highest window cosine score. Longer passages have more chances for a high score. Each document appears at most once in a ranking. A gold passage outside the first ten contributes zero reciprocal rank. Intervals use 2,000 question-level bootstrap draws with seed 0 and describe each condition separately.

The audit files record sampled checks of query embeddings, audio windows and ranking scores. The timing file describes the original pilot and its time budget. The shared notebook removes the original calendar deadline and saves locally by default. These changes leave the retrieval protocol unchanged.
