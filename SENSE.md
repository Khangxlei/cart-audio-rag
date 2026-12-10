# SENSE baseline on Spoken-SQuAD

**Retrieval.** SENSE had higher MRR@10 than CART on clean audio, at +5 dB and at 0 dB. At −5 dB, CART led by 0.1009 (0.6046 vs. 0.5037).

**Downstream question answering.** On clean audio, SENSE and CART had similar token F1 (0.6362 vs. 0.6330). CART scored 0.0240 higher at 0 dB and 0.0255 higher at −5 dB.

This independent run used the released SENSE model without fine-tuning. All SENSE numbers below come from the [saved rankings and predictions](results/sense/). The earlier SENSE entries in [REPORT.md](results/REPORT.md) came from a separate run.

## Experimental setup

We used the project's [Spoken-SQuAD](https://huggingface.co/datasets/AudioLLMs/spoken_squad_test) split (seed 13) and the audio conditions specified in the [retrieval](scripts/04_eval_retrieval.py) and [QA](scripts/05_eval_qa.py) scripts.

| Evaluation | Questions per condition | Audio conditions |
| --- | ---: | --- |
| Retrieval | 4,021 | Clean, +5 dB, 0 dB, −5 dB |
| Downstream QA | 400 | Clean, 0 dB, −5 dB |

The decibel values indicate the signal-to-noise ratio. Lower values mean more noise. We left the clean recordings unchanged. For each noisy condition, we used the project's [synthetic speech-shaped noise](cart/audio.py) (`babble`, seed 1) on each full recording before splitting it into windows.

### How SENSE ranks a passage

1. [BGE-M3](https://huggingface.co/BAAI/bge-m3) encoded each written question as a vector.
2. [SENSE](https://huggingface.co/LIA-AvignonUniversity/SENSE) encoded each 15-second audio window. We aligned the last window with the end of the recording, so it could overlap the preceding window. Shorter clips kept their original length. This produced 8,696 windows from 1,896 passages per condition.
3. We computed cosine similarity between the question and each window. The baseline used the highest score for each passage and ranked the 1,896 passages. Each passage could appear only once in a ranking.

The 15-second windows and the pooling comparison were specific to this SENSE implementation. All systems ranked the same passages. SENSE used the audio directly for retrieval and required transcripts only for downstream QA.

## Retrieval effectiveness

MRR@10 is the mean reciprocal rank of the annotated answer passage across the 4,021 test questions. A passage ranked below tenth contributes zero. The table combines the [project results](results/retrieval.json) and the [SENSE results](results/sense/summary.csv).

| System | Clean | +5 dB | 0 dB | −5 dB |
| --- | ---: | ---: | ---: | ---: |
| BM25 / Whisper 1-best | 0.7892 | 0.7760 | 0.7521 | 0.5736 |
| Uniform N-best fusion | 0.7961 | 0.7891 | 0.7646 | 0.5879 |
| Dense retrieval / 1-best | 0.6984 | 0.6955 | 0.6712 | 0.5121 |
| CART | 0.7960 | 0.7883 | 0.7694 | 0.6046 |
| **SENSE** | 0.8248 | 0.8166 | 0.7841 | 0.5037 |
| BM25 / reference transcript | 0.8081 | 0.8081 | 0.8081 | 0.8081 |

At −5 dB, CART ranked the answer passage first for 52.08% of questions and SENSE did so for 39.49%. On clean audio and at +5 dB, SENSE also exceeded BM25 on reference transcripts. That row measures how BM25 performs with accurate text.

### SENSE passage scoring

We reused the same audio windows and embeddings to compare three ways of scoring a passage. **Max** uses its highest window score, **Mean** averages all window scores, and **Top-2 Mean** averages the two highest. For the 20 passages with one window, all three use that single score.

| Audio | Max | Mean | Top-2 Mean |
| --- | ---: | ---: | ---: |
| Clean | 0.8248 | 0.6670 | 0.7864 |
| +5 dB | 0.8166 | 0.6592 | 0.7744 |
| 0 dB | 0.7841 | 0.6305 | 0.7467 |
| −5 dB | 0.5037 | 0.4232 | 0.4926 |

Max had the highest MRR@10 in all four conditions. At −5 dB, Top-2 Mean placed the answer passage in the top ten for eight more questions than Max, while Max ranked it first for 70 more questions. MRR@10 rewards early hits more heavily than Recall@10 does.

This was an exploratory comparison on the test set. We kept the original Max rankings for QA. The [pooling results](results/sense/pooling/summary.csv) include paired bootstrap intervals. Passage length can affect Max because a longer recording offers more chances for a high score.

## Downstream question answering

We sampled 400 test questions without replacement using seed 7 and reused those questions across all three QA conditions. For each question, Qwen2.5-1.5B-Instruct received the plain transcripts of the three highest-ranked passages under the corresponding noise condition.

**Why we ran Whisper again.** The saved rankings contain passage IDs and similarity scores. Qwen needs the words spoken in those passages. The [project transcription script](scripts/02_run_asr.py) stores them under `runs/asr/small.en/`, and [`.gitignore`](.gitignore) excludes `runs/`. The original cache was unavailable, so we used Whisper small.en with eight beams to transcribe the retrieved passages. We generated 816 transcripts for clean audio, 814 at 0 dB and 771 at −5 dB. The SENSE rankings stayed fixed throughout this step.

### Token F1

The [project scoring code](cart/metrics.py) normalizes each answer and measures word overlap with the reference answers. Token F1 is the harmonic mean of word precision and recall. Each question receives its highest F1 across references, and the table reports the mean over the 400 questions.

| Audio | BM25 / Whisper 1-best | CART | SENSE | SENSE − CART |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0.6296 | 0.6330 | 0.6362 | +0.0032 |
| 0 dB | 0.5712 | 0.5785 | 0.5545 | −0.0240 |
| −5 dB | 0.3311 | 0.3212 | 0.2957 | −0.0255 |

At 0 dB, SENSE led CART by 0.0147 in retrieval MRR@10 but trailed by 0.0240 in token F1. The two metrics cover different sample sizes. The [archived QA results](results/qa.json) contain aggregate scores, and the regenerated transcripts may differ from the originals. The comparisons are descriptive. We did not run a paired significance test between SENSE and the other systems.

### SENSE QA results

| Audio | Gold passage in top 3 | EM | Token F1 | 95% CI for F1 | LLM judge |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 356/400 | 0.5425 | 0.6362 | 0.5906–0.6775 | 0.6800 |
| 0 dB | 334/400 | 0.4625 | 0.5545 | 0.5099–0.5986 | 0.5925 |
| −5 dB | 232/400 | 0.2225 | 0.2957 | 0.2540–0.3377 | 0.3250 |

Even when the answer passage appeared in the top three, mean token F1 fell from 0.6996 on clean audio to 0.4298 at −5 dB. The [QA summary](results/sense/qa/summary.csv) reports these scores for a different set of retrieval hits in each condition, so this difference alone cannot isolate the effect of transcription errors.

EM measures exact match after normalization. The 95% intervals use 2,000 question-level bootstrap samples with seed 0. Questions sharing a passage may be correlated. Qwen also served as the judge and marked 13 normalized exact matches as wrong across 1,200 predictions. We use token F1 and EM as the primary answer metrics.

## Reproduction

1. Run [sense_retrieval.ipynb](notebooks/sense_retrieval.ipynb) with `USE_DRIVE = True` to save the rankings and embeddings. The [retrieval protocol](results/sense/protocol.json) records the dataset and model revisions.
2. In [sense_pooling.ipynb](notebooks/sense_pooling.ipynb), set `RUN_PATH` to the saved retrieval directory to reuse those embeddings.
3. In [sense_qa.ipynb](notebooks/sense_qa.ipynb), set `ORIGINAL_RUN` to the retrieval folder name. Choose `ASR_MODE = 'regenerate'` and a fresh output folder to follow the [QA protocol](results/sense/qa/protocol.json).

To check the saved rankings and predictions offline, run these commands from the repository root with Python and NumPy installed.

```bash
python results/sense/verify.py
python results/sense/pooling/verify.py
python results/sense/qa/verify.py
```

The checks recompute metrics from saved outputs. The notebooks rerun model inference.

## Reference

Mdhaffar, S., Elleuch, H., Chellaf, C., Nguyen, H., & Estève, Y. (2025). [SENSE models: an open source solution for multilingual and multimodal semantic-based tasks](https://arxiv.org/abs/2509.12093). IEEE ASRU 2025.
