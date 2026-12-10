# SENSE passage scoring

**Max gave the highest MRR@10 under all four audio conditions.** The comparison keeps the original [SENSE baseline](../README.md) fixed. It asks how the choice of score for a multi-window recording affects retrieval.

Each row uses the same 4,021 questions, 1,896 passages and 8,696 speech windows. The 15-second windows, speech and text encoders, noise and corpus order are shared across the three methods. Max uses the strongest window match. Mean averages all window cosine scores. Top-2 Mean averages the two highest scores. For the 20 recordings with one window, all three rules give the same score.

## Results

| Audio | Max MRR@10 | Mean MRR@10 | Top-2 Mean MRR@10 | Max minus Top-2 Mean, paired 95% CI |
|---|---:|---:|---:|---:|
| Clean | 0.8248 | 0.6670 | 0.7864 | +0.0384 [0.0308, 0.0461] |
| +5 dB | 0.8166 | 0.6592 | 0.7744 | +0.0422 [0.0346, 0.0504] |
| 0 dB | 0.7841 | 0.6305 | 0.7467 | +0.0374 [0.0300, 0.0454] |
| −5 dB | 0.5037 | 0.4232 | 0.4926 | +0.0111 [0.0033, 0.0196] |

At −5 dB, Top-2 Mean retrieved the gold passage in the first ten for eight more questions than Max (3,017 vs. 3,009). Max placed it first for 70 more questions (1,588 vs. 1,518). MRR gives more weight to early hits, so this distinction matters.

The [full summary](summary.csv) reports each alternative minus Max. The last column above reverses the sign and interval endpoints to express the advantage of Max. Wins, ties and losses refer to per-question reciprocal rank relative to Max. A gold passage below rank ten receives zero.

Intervals use 2,000 paired question-level bootstrap samples with seed 0. They are exploratory and unadjusted for multiple comparisons. Questions sharing a passage may be correlated. These results concern retrieval with fixed 15-second windows. There is no development-set tuning or downstream answer generation in this comparison.

## Reproduction

- **Offline check.** From the repository root with Python and NumPy installed, run `python results/sense/pooling/verify.py`. It checks all 12 rows, including the bootstrap intervals, against the four ranking files and checks Max against the [original rankings](../). It requires the original baseline files in the parent directory.
- **Recompute from vectors.** Run [sense_retrieval.ipynb](../../../notebooks/sense_retrieval.ipynb) with persistent storage, then point [sense_pooling.ipynb](../../../notebooks/sense_pooling.ipynb) to that run folder. It needs the 241 NPZ files in the embeddings directory and the original manifest and rankings, either uncompressed or in CART_SENSE_checked.zip. The scoring notebook can run on CPU.
- **Audit.** The [recorded checks](audit.json) show identical Max document IDs in identical order across 16,084 top-ten lists. The largest absolute score difference was below 0.000001. Each JSONL file contains one entry per question with the gold passage, rank and ten scored passages for each method. The original embeddings are excluded.
