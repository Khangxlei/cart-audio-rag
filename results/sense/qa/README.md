# SENSE downstream question answering

This independent run tests whether the passages retrieved by [SENSE Max](../README.md) support short answers. Retrieval compares question embeddings with speech embeddings. The reader still relies on Whisper transcripts for the top three passages in the corresponding audio condition.

## Results

Each condition uses the same 400 questions. A hit means the annotated gold passage appeared in the top three. Exact match (EM) and token F1 use the project’s SQuAD normalization and the best score across reference answers.

| Audio | Retrieval hits | Exact matches | EM | Token F1 | 95% F1 interval | F1 on hits | F1 on misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 356/400 | 217/400 | 0.5425 | 0.6362 | 0.5906–0.6775 | 0.6996 | 0.1232 |
| 0 dB | 334/400 | 185/400 | 0.4625 | 0.5545 | 0.5099–0.5986 | 0.6315 | 0.1648 |
| −5 dB | 232/400 | 89/400 | 0.2225 | 0.2957 | 0.2540–0.3377 | 0.4298 | 0.1107 |

With increasing noise, retrieval missed more gold passages and F1 also declined among questions whose gold passage was retrieved. The hit and miss subsets change across conditions. These averages cannot isolate the causal effect of transcript quality.

The optional judge uses the same Qwen model as the reader. Its verdicts rejected 13 normalized exact matches across 1,200 predictions. The files preserve these verdicts for auditing. Use EM and token F1 as the primary answer metrics.

## Method and limits

- The project split has 4,021 held-out questions over 1,896 recordings. Sampling follows the project QA script with NumPy seed 7, 400 indices without replacement, sorted in dataset order. The QA subset covers 354 distinct gold passages. The +5 dB condition was evaluated for retrieval only.
- Rankings use the existing maximum window cosine score. Only the required 2,401 passage-condition pairs were transcribed. This run regenerated Whisper small.en transcripts with beam size 8 and noise seed 1. The original team's transcript cache was unavailable.
- Qwen2.5-1.5B-Instruct used the project's plain-context prompt and greedy decoding. The 95% intervals are percentile intervals from 2,000 question-level bootstrap draws with seed 0. Questions sharing passages may be correlated.
- The archived BM25 and CART QA summaries contain aggregate metrics. Treat comparisons as descriptive. Identical historical transcripts and per-question alignment cannot be established from those summaries. The group’s BM25 vs. CART p-values do not apply to SENSE.

## Check the export

From the repository root with NumPy installed and the three original SENSE ranking files in the parent directory, run

```bash
python results/sense/qa/verify.py
```

The check matches the sampled IDs, gold passages and top-three lists to the retrieval outputs, then recomputes the answer metrics, hit counts, judge summaries and intervals. It uses the exported references. It does not reconstruct the audio, validate transcript hashes from the original texts or rerun inference.

## Reproduce the run

Open [sense_qa.ipynb](../../../notebooks/sense_qa.ipynb) in a fresh Colab GPU session. Select `regenerate` and a fresh output folder. The notebook can fetch the pinned ranking files or use the original retrieval archive. The shared copy has English instructions and a pinned GitHub fallback. Sampling, generation and scoring match the run notebook. Library versions and hardware may affect the generated text.

[protocol.json](protocol.json) records the configuration and fingerprints. [summary.csv](summary.csv) includes conditional scores and judge diagnostics. [qa.json](qa.json) follows the project's aggregate format. Each predictions file contains IDs, ranked passages, references, predictions and scores. This directory keeps the independent run separate from the original group summaries.
