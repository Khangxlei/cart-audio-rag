"""Quick check that SENSE loads and embeds speech into the BGE-M3 space.

Embeds the first N clean passages (whole and 20 s windows), their gold
transcripts with BGE-M3, and the questions; prints matched vs mismatched
cosines and a small retrieval accuracy, plus throughput.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from cart import audio as A
from cart.config import DATA
from cart.data import read_jsonl
from cart.sense import SenseEncoder, SenseIndex, TextEncoder

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
corpus = read_jsonl(DATA / "corpus.jsonl")[:N]
ids = {c["doc_id"] for c in corpus}
qs = [q for q in read_jsonl(DATA / "queries.jsonl") if q["gold_doc_id"] in ids]

t0 = time.time()
enc = SenseEncoder()
txt = TextEncoder()
print("load s", round(time.time() - t0, 1), flush=True)

t0 = time.time()
whole, wins, owner, dur = [], [], [], 0.0
for j, c in enumerate(corpus):
    x = A.load(DATA.parent / c["audio"])
    dur += len(x) / A.SR
    whole.append(enc.embed(x)[0])
    w = enc.embed(x, (20.0, 10.0))
    wins.append(w)
    owner += [j] * len(w)
el = time.time() - t0
print(f"embedded {N} passages, {dur/60:.1f} min audio in {el:.1f}s -> {dur/el:.0f}x realtime", flush=True)
whole = np.stack(whole)
print("emb dim", whole.shape, "norms", np.linalg.norm(whole, axis=1)[:3])

gold = txt.encode([c["gold_text"] for c in corpus])
sim = whole @ gold.T
print("speech-vs-own-transcript cos mean", sim.diagonal().mean().round(3),
      "vs other transcripts", ((sim.sum() - sim.trace()) / (N * N - N)).round(3))
print("speech->transcript R@1", (sim.argmax(1) == np.arange(N)).mean().round(3))

qv = txt.encode([q["question"] for q in qs])
pos = {c["doc_id"]: i for i, c in enumerate(corpus)}
gidx = np.array([pos[q["gold_doc_id"]] for q in qs])
for name, idx in [("whole", SenseIndex([c["doc_id"] for c in corpus], whole, np.arange(N))),
                  ("w20-max", SenseIndex([c["doc_id"] for c in corpus], np.concatenate(wins), np.array(owner), "max")),
                  ("w20-mean", SenseIndex([c["doc_id"] for c in corpus], np.concatenate(wins), np.array(owner), "mean")),
                  ("w20-max-center", SenseIndex([c["doc_id"] for c in corpus], np.concatenate(wins), np.array(owner), "max", True, qv.mean(0)))]:
    S = np.stack([idx.scores_from_qvec(q) for q in qv])
    rank = (S > S[np.arange(len(qs)), gidx][:, None]).sum(1)
    print(f"{name:15s} questions={len(qs)}  R@1={np.mean(rank == 0):.3f}  MRR={np.mean(1/(rank+1)):.3f}")
# text-side reference: BGE-M3 on gold transcript
S = qv @ gold.T
rank = (S > S[np.arange(len(qs)), gidx][:, None]).sum(1)
print(f"{'bge-m3/gold':15s} R@1={np.mean(rank == 0):.3f}  MRR={np.mean(1/(rank+1)):.3f}")
print("SMOKE OK")
