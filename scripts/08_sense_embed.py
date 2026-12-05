"""Embed every passage's audio with SENSE, under each noise condition.

The audio is degraded with exactly the same call and seed as the ASR stage
(02_run_asr.py), so SENSE and the transcript-based systems see the same signal.
For every passage we store the whole-passage embedding and the embeddings of
overlapping 10/20/30 s windows (cart/sense.py: WINDOWS).

Output: runs/sense/<condition>.npz with, per window setting k,
  emb_<k>    (n_vectors, 1024) float32, L2-normalised
  owner_<k>  (n_vectors,) index into doc_ids
plus the encoding time per setting, for the index-cost table.

Resumable: a partial file is checkpointed every --ckpt passages and picked up
again, so a walltime cut loses at most that many passages.
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from cart import audio as A
from cart.config import DATA, RUNS
from cart.data import read_jsonl
from cart.sense import WINDOWS, SenseEncoder


def save(path, doc_ids, store, timing, audio_s):
    arrs = {"doc_ids": np.array(doc_ids)}
    for k, (embs, owners) in store.items():
        arrs[f"emb_{k}"] = (np.concatenate(embs) if embs else np.zeros((0, 1024))).astype(np.float32)
        arrs[f"owner_{k}"] = np.array(owners, dtype=np.int64)
    arrs["timing"] = np.array(json.dumps({"encode_s": timing, "audio_s": audio_s}))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrs)
    tmp.replace(path)


def load_partial(path):
    z = np.load(path, allow_pickle=False)
    doc_ids = z["doc_ids"].tolist()
    store = {k: ([z[f"emb_{k}"]], z[f"owner_{k}"].tolist()) for k in WINDOWS}
    t = json.loads(str(z["timing"]))
    return doc_ids, store, t["encode_s"], t["audio_s"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["clean", "snr5", "snr0", "snr-5"])
    ap.add_argument("--ckpt", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out_dir = RUNS / "sense"
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = read_jsonl(DATA / "corpus.jsonl")
    if a.limit:
        corpus = corpus[: a.limit]
    enc = SenseEncoder()

    for cond in a.conditions:
        final = out_dir / f"{cond}.npz"
        part = out_dir / f"{cond}.partial.npz"
        if final.exists():
            print(f"[{cond}] already complete, skipping", flush=True)
            continue
        if part.exists():
            doc_ids, store, timing, audio_s = load_partial(part)
            print(f"[{cond}] resuming after {len(doc_ids)} passages", flush=True)
        else:
            doc_ids, store = [], {k: ([], []) for k in WINDOWS}
            timing, audio_s = {k: 0.0 for k in WINDOWS}, 0.0
        done = set(doc_ids)
        todo = [d for d in corpus if d["doc_id"] not in done]
        t0 = time.time()
        for i, d in enumerate(todo, 1):
            x = A.degrade(A.load(DATA.parent / d["audio"]), cond, seed=1)
            j = len(doc_ids)
            doc_ids.append(d["doc_id"])
            audio_s += len(x) / A.SR
            for k, w in WINDOWS.items():
                ts = time.time()
                e = enc.embed(x, w)
                timing[k] += time.time() - ts
                store[k][0].append(e)
                store[k][1].extend([j] * len(e))
            if i % a.ckpt == 0:
                save(part, doc_ids, store, timing, audio_s)
                el = time.time() - t0
                print(f"  [{cond}] {i}/{len(todo)}  {el/i:.2f}s/passage  "
                      f"eta {(len(todo)-i)*el/i/60:.1f} min", flush=True)
        save(final, doc_ids, store, timing, audio_s)
        if part.exists():
            part.unlink()
        print(f"[{cond}] done in {(time.time()-t0)/60:.1f} min; "
              f"encode s per audio hour: "
              + ", ".join(f"{k}={v/audio_s*3600:.1f}" for k, v in timing.items()), flush=True)
    print("SENSE EMBED COMPLETE")
