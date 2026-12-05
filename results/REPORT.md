# CART: Confidence-Aware Retrieval for Audio RAG - experimental results

Recognizer: `faster-whisper small.en`, beam search with 8 beams. CART configuration (tuned on the dev split): tau=0.8, lambda=2.0, alpha=0.5, theta=0.55.

SENSE baseline: `LIA-AvignonUniversity/SENSE` speech encoder on the passage audio, questions embedded with its teacher `BAAI/bge-m3`; no recognizer in the loop. Passage pooling chosen on the dev split: window=w20, pooling=max, mean-centering=True.

## 1. Transcription quality per condition

| condition | WER % | NE-WER % | non-NE WER % | words below tau % | conf AUC | low-conf words with an alternative % |
|---|---|---|---|---|---|---|
| clean | 4.2 | 11.0 | 2.8 | 9.1 | 0.848 | 19.8 |
| babble 5 dB | 5.7 | 14.3 | 4.0 | 11.4 | 0.831 | 21.4 |
| babble 0 dB | 10.9 | 21.5 | 8.7 | 17.3 | 0.827 | 26.1 |
| babble -5 dB | 37.2 | 49.4 | 34.7 | 49.4 | 0.772 | 22.4 |

## 2. Retrieval effectiveness (held-out test queries)

`*` = significantly better than BM25 / 1-best, `v` = significantly worse (two-sided paired bootstrap on reciprocal rank, 5000 resamples, p < 0.05; p values below 1/5000 = 2e-4 cannot be resolved by this test).

### clean  (WER 4.2%, n=4021 queries over 1896 passages)

| system | R@1 | R@5 | R@10 | nDCG@10 | MRR | MRR 95% CI | ms/query |
|---|---|---|---|---|---|---|---|
| BM25 / reference transcript (upper bound) | 0.7394 | 0.8985 | 0.9281 | 0.8376 | 0.8081* | [0.798, 0.818] | 0.06 |
| BM25 / Whisper 1-best (baseline 1) | 0.7197 | 0.8814 | 0.9142 | 0.8198 | 0.7892 | [0.778, 0.800] | 0.06 |
| Uniform N-best fusion (baseline 2) | 0.7277 | 0.8863 | 0.9184 | 0.8260 | 0.7961* | [0.785, 0.806] | 0.06 |
| Dense retrieval / 1-best (baseline 3) | 0.5944 | 0.8341 | 0.8993 | 0.7471 | 0.6984v | [0.687, 0.711] | 3.43 |
| BGE-M3 / 1-best (SENSE's text teacher) | 0.7093 | 0.9199 | 0.9560 | 0.8374 | 0.7988 | [0.788, 0.809] | 11.70 |
| SENSE speech-to-text, no ASR (baseline 4, SOTA) | 0.7627 | 0.9358 | 0.9649 | 0.8679 | 0.8364* | [0.827, 0.846] | 12.11 |
| CART (ours) | 0.7262 | 0.8876 | 0.9199 | 0.8263 | 0.7960* | [0.785, 0.806] | 32.80 |

### babble 5 dB  (WER 5.7%, n=4021 queries over 1896 passages)

| system | R@1 | R@5 | R@10 | nDCG@10 | MRR | MRR 95% CI | ms/query |
|---|---|---|---|---|---|---|---|
| BM25 / reference transcript (upper bound) | 0.7394 | 0.8985 | 0.9281 | 0.8376 | 0.8081* | [0.798, 0.818] | 0.06 |
| BM25 / Whisper 1-best (baseline 1) | 0.7048 | 0.8717 | 0.9048 | 0.8075 | 0.7760 | [0.765, 0.787] | 0.06 |
| Uniform N-best fusion (baseline 2) | 0.7202 | 0.8811 | 0.9135 | 0.8195 | 0.7891* | [0.778, 0.799] | 0.06 |
| Dense retrieval / 1-best (baseline 3) | 0.5906 | 0.8279 | 0.9000 | 0.7450 | 0.6955v | [0.684, 0.708] | 3.45 |
| BGE-M3 / 1-best (SENSE's text teacher) | 0.7068 | 0.9152 | 0.9520 | 0.8338 | 0.7953* | [0.785, 0.805] | 11.76 |
| SENSE speech-to-text, no ASR (baseline 4, SOTA) | 0.7503 | 0.9276 | 0.9629 | 0.8610 | 0.8279* | [0.818, 0.837] | 12.22 |
| CART (ours) | 0.7157 | 0.8841 | 0.9162 | 0.8196 | 0.7883* | [0.777, 0.798] | 38.42 |

### babble 0 dB  (WER 10.9%, n=4021 queries over 1896 passages)

| system | R@1 | R@5 | R@10 | nDCG@10 | MRR | MRR 95% CI | ms/query |
|---|---|---|---|---|---|---|---|
| BM25 / reference transcript (upper bound) | 0.7394 | 0.8985 | 0.9281 | 0.8376 | 0.8081* | [0.798, 0.818] | 0.06 |
| BM25 / Whisper 1-best (baseline 1) | 0.6802 | 0.8488 | 0.8866 | 0.7849 | 0.7521 | [0.740, 0.764] | 0.11 |
| Uniform N-best fusion (baseline 2) | 0.6936 | 0.8572 | 0.8968 | 0.7968 | 0.7646* | [0.753, 0.775] | 0.06 |
| Dense retrieval / 1-best (baseline 3) | 0.5660 | 0.8115 | 0.8759 | 0.7208 | 0.6712v | [0.658, 0.684] | 3.46 |
| BGE-M3 / 1-best (SENSE's text teacher) | 0.6854 | 0.9015 | 0.9416 | 0.8177 | 0.7774* | [0.767, 0.788] | 11.79 |
| SENSE speech-to-text, no ASR (baseline 4, SOTA) | 0.7242 | 0.9125 | 0.9537 | 0.8420 | 0.8058* | [0.796, 0.816] | 12.22 |
| CART (ours) | 0.6976 | 0.8645 | 0.9040 | 0.8022 | 0.7694* | [0.758, 0.780] | 55.74 |

### babble -5 dB  (WER 37.2%, n=4021 queries over 1896 passages)

| system | R@1 | R@5 | R@10 | nDCG@10 | MRR | MRR 95% CI | ms/query |
|---|---|---|---|---|---|---|---|
| BM25 / reference transcript (upper bound) | 0.7394 | 0.8985 | 0.9281 | 0.8376 | 0.8081* | [0.798, 0.818] | 0.06 |
| BM25 / Whisper 1-best (baseline 1) | 0.4942 | 0.6767 | 0.7364 | 0.6128 | 0.5736 | [0.559, 0.587] | 0.06 |
| Uniform N-best fusion (baseline 2) | 0.5101 | 0.6894 | 0.7498 | 0.6269 | 0.5879* | [0.574, 0.602] | 0.06 |
| Dense retrieval / 1-best (baseline 3) | 0.4089 | 0.6511 | 0.7463 | 0.5680 | 0.5121v | [0.499, 0.526] | 3.45 |
| BGE-M3 / 1-best (SENSE's text teacher) | 0.5103 | 0.7453 | 0.8217 | 0.6614 | 0.6107* | [0.598, 0.624] | 11.76 |
| SENSE speech-to-text, no ASR (baseline 4, SOTA) | 0.4544 | 0.7145 | 0.7951 | 0.6195 | 0.5639 | [0.552, 0.578] | 12.29 |
| CART (ours) | 0.5208 | 0.7147 | 0.7722 | 0.6451 | 0.6046* | [0.591, 0.618] | 73.36 |

## 3. Queries that mention a named entity

ASR errors concentrate on names, so this is where CART is supposed to pay off.

| condition | n (NE queries) | BM25 MRR | CART MRR | SENSE MRR | n (other) | BM25 MRR | CART MRR | SENSE MRR |
|---|---|---|---|---|---|---|---|---|
| clean | 2400 | 0.8290 | 0.8379 | 0.8603 | 1621 | 0.7303 | 0.7339 | 0.8009 |
| babble 5 dB | 2400 | 0.8131 | 0.8275 | 0.8478 | 1621 | 0.7211 | 0.7302 | 0.7984 |
| babble 0 dB | 2400 | 0.7841 | 0.8045 | 0.8250 | 1621 | 0.7046 | 0.7175 | 0.7776 |
| babble -5 dB | 2400 | 0.5941 | 0.6306 | 0.5785 | 1621 | 0.5431 | 0.5662 | 0.5422 |

## 3b. CART vs. SENSE

Head-to-head paired bootstrap on reciprocal rank (two-sided, 5000 resamples). SENSE never sees a transcript, so the comparison asks whether fixing retrieval *on top of* ASR beats skipping ASR altogether.

| condition | WER % | CART MRR | SENSE MRR | CART - SENSE | p | BGE-M3 / 1-best MRR |
|---|---|---|---|---|---|---|
| clean | 4.2 | 0.7960 | 0.8364 | -0.0404 | < 2e-4 | 0.7988 |
| babble 5 dB | 5.7 | 0.7883 | 0.8279 | -0.0396 | < 2e-4 | 0.7953 |
| babble 0 dB | 10.9 | 0.7694 | 0.8058 | -0.0364 | < 2e-4 | 0.7774 |
| babble -5 dB | 37.2 | 0.6046 | 0.5639 | +0.0407 | < 2e-4 | 0.6107 |

### SENSE passage-pooling sensitivity (test MRR)

Selected on dev (pooled over conditions): **w20-max-center**. Shown for transparency; selection never used test queries.

| variant | dev MRR (pooled) | clean | babble 5 dB | babble 0 dB | babble -5 dB |
|---|---|---|---|---|---|
| whole-max | 0.6577 | 0.7314 | 0.7221 | 0.6951 | 0.4482 |
| whole-max-center | 0.6800 | 0.7561 | 0.7483 | 0.7186 | 0.4889 |
| w10-max | 0.7528 | 0.8421 | 0.8320 | 0.8011 | 0.4971 |
| w10-max-center | 0.7614 | 0.8437 | 0.8329 | 0.8076 | 0.5167 |
| w10-mean | 0.6410 | 0.7088 | 0.7014 | 0.6795 | 0.4508 |
| w10-mean-center | 0.6650 | 0.7184 | 0.7115 | 0.6890 | 0.5093 |
| w20-max | 0.7613 | 0.8321 | 0.8249 | 0.8024 | 0.5436 |
| w20-max-center (selected) | 0.7668 | 0.8382 | 0.8298 | 0.8080 | 0.5717 |
| w20-mean | 0.6565 | 0.7154 | 0.7083 | 0.6887 | 0.4993 |
| w20-mean-center | 0.6716 | 0.7260 | 0.7196 | 0.7013 | 0.5352 |
| w30-max | 0.7426 | 0.8161 | 0.8055 | 0.7772 | 0.5296 |
| w30-max-center | 0.7536 | 0.8170 | 0.8102 | 0.7854 | 0.5539 |
| w30-mean | 0.6597 | 0.7208 | 0.7132 | 0.6912 | 0.4948 |
| w30-mean-center | 0.6720 | 0.7290 | 0.7220 | 0.7053 | 0.5175 |

## 4. Ablations

`*` = significantly better than full CART, `v` = significantly worse (two-sided paired bootstrap, p < 0.05). A variant marked `v` is one whose removed component was doing real work.

### clean

| variant | R@1 | MRR | ms/query |
|---|---|---|---|
| cart | 0.7262 | 0.7960 | 36.64 |
| -phonetic | 0.7249 | 0.7937v | 0.06 |
| -alt_index | 0.7207 | 0.7913v | 36.51 |
| -conf_gate | 0.6735 | 0.7511v | 36.53 |
| -conf_targeting | 0.7332 | 0.8027* | 106.66 |

### babble 5 dB

| variant | R@1 | MRR | ms/query |
|---|---|---|---|
| cart | 0.7157 | 0.7883 | 43.61 |
| -phonetic | 0.7152 | 0.7854v | 0.06 |
| -alt_index | 0.7055 | 0.7794v | 43.11 |
| -conf_gate | 0.6571 | 0.7337v | 43.04 |
| -conf_targeting | 0.7279 | 0.7979* | 107.15 |

### babble 0 dB

| variant | R@1 | MRR | ms/query |
|---|---|---|---|
| cart | 0.6976 | 0.7694 | 62.04 |
| -phonetic | 0.6899 | 0.7618v | 0.06 |
| -alt_index | 0.6879 | 0.7603v | 62.43 |
| -conf_gate | 0.6252 | 0.6996v | 62.10 |
| -conf_targeting | 0.7075 | 0.7793* | 109.66 |

### babble -5 dB

| variant | R@1 | MRR | ms/query |
|---|---|---|---|
| cart | 0.5208 | 0.6046 | 81.22 |
| -phonetic | 0.5058 | 0.5848v | 0.06 |
| -alt_index | 0.5116 | 0.5949v | 80.96 |
| -conf_gate | 0.3778 | 0.4639v | 81.12 |
| -conf_targeting | 0.5382 | 0.6195* | 92.82 |

## 5. Downstream question answering

Reader: `Qwen/Qwen2.5-1.5B-Instruct`, top-3 retrieved segments as context. `*` = significantly better than BM25 / 1-best on token-F1, `v` = significantly worse (two-sided paired bootstrap, p < 0.05).

### clean  (n=400)

| system | EM | token-F1 | F1 95% CI | LLM judge |
|---|---|---|---|---|
| BM25 / reference transcript (upper bound) | 0.5850 | 0.6632* | [0.619, 0.705] | 0.7100 |
| BM25 / Whisper 1-best (baseline 1) | 0.5300 | 0.6296 | [0.585, 0.672] | 0.6775 |
| Uniform N-best fusion (baseline 2) | 0.5275 | 0.6308 | [0.587, 0.672] | 0.6775 |
| CART (ours) | 0.5325 | 0.6330 | [0.589, 0.674] | 0.6825 |
| cart+altctx | 0.4875 | 0.5794v | [0.534, 0.624] | 0.6300 |
| SENSE speech-to-text, no ASR (baseline 4, SOTA) | 0.5525 | 0.6508 | [0.606, 0.693] | 0.6950 |

### babble 0 dB  (n=400)

| system | EM | token-F1 | F1 95% CI | LLM judge |
|---|---|---|---|---|
| BM25 / reference transcript (upper bound) | 0.5850 | 0.6632* | [0.619, 0.705] | 0.7100 |
| BM25 / Whisper 1-best (baseline 1) | 0.4700 | 0.5712 | [0.527, 0.614] | 0.6125 |
| Uniform N-best fusion (baseline 2) | 0.4750 | 0.5708 | [0.526, 0.614] | 0.6175 |
| CART (ours) | 0.4800 | 0.5785 | [0.535, 0.621] | 0.6275 |
| cart+altctx | 0.4350 | 0.5463 | [0.500, 0.589] | 0.5925 |
| SENSE speech-to-text, no ASR (baseline 4, SOTA) | 0.5050 | 0.6006 | [0.557, 0.643] | 0.6500 |

### babble -5 dB  (n=400)

| system | EM | token-F1 | F1 95% CI | LLM judge |
|---|---|---|---|---|
| BM25 / reference transcript (upper bound) | 0.5850 | 0.6632* | [0.619, 0.705] | 0.7100 |
| BM25 / Whisper 1-best (baseline 1) | 0.2525 | 0.3311 | [0.289, 0.373] | 0.3675 |
| Uniform N-best fusion (baseline 2) | 0.2475 | 0.3286 | [0.287, 0.371] | 0.3650 |
| CART (ours) | 0.2350 | 0.3212 | [0.282, 0.363] | 0.3575 |
| cart+altctx | 0.2200 | 0.2985v | [0.259, 0.340] | 0.3500 |
| SENSE speech-to-text, no ASR (baseline 4, SOTA) | 0.2400 | 0.3172 | [0.276, 0.359] | 0.3500 |

## 6. Index cost

| condition | system | vocabulary | postings | phonetic terms |
|---|---|---|---|---|
| clean | BM25 / Whisper 1-best (baseline 1) | 22588 | 153972 | 0 |
| clean | Uniform N-best fusion (baseline 2) | 26284 | 160284 | 0 |
| clean | CART (ours) | 25056 | 157923 | 10568 |
| babble 5 dB | BM25 / Whisper 1-best (baseline 1) | 22319 | 153705 | 0 |
| babble 5 dB | Uniform N-best fusion (baseline 2) | 26593 | 161457 | 0 |
| babble 5 dB | CART (ours) | 25356 | 159014 | 12761 |
| babble 0 dB | BM25 / Whisper 1-best (baseline 1) | 21972 | 152473 | 0 |
| babble 0 dB | Uniform N-best fusion (baseline 2) | 27392 | 164714 | 0 |
| babble 0 dB | CART (ours) | 26152 | 161576 | 17386 |
| babble -5 dB | BM25 / Whisper 1-best (baseline 1) | 17909 | 155185 | 0 |
| babble -5 dB | Uniform N-best fusion (baseline 2) | 22938 | 179486 | 0 |
| babble -5 dB | CART (ours) | 21991 | 173189 | 20071 |

SENSE index (w20): dense 1024-d vectors, GPU encoding cost of the audio (the transcript systems' cost is the ASR pass instead).

| condition | vectors | GPU s per audio hour | speed vs real time |
|---|---|---|---|
| clean | 10730 | 36 | 99x |
| babble 5 dB | 10730 | 36 | 99x |
| babble 0 dB | 10730 | 36 | 100x |
| babble -5 dB | 10730 | 36 | 99x |

## 7. Figures

![fig_retrieval_vs_wer.png](fig_retrieval_vs_wer.png)
![fig_ne_wer.png](fig_ne_wer.png)
![fig_sensitivity.png](fig_sensitivity.png)
