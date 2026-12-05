"""Choose how SENSE window embeddings are turned into a passage score.

SENSE is used off the shelf, but a Spoken-SQuAD passage (61 s on average) is
far longer than the Common Voice clips it was trained on, so *how* a passage is
embedded is a real design choice:

  window   whole passage | 10 s / 20 s / 30 s windows, 50 % overlap
  pooling  max  (best-matching window)  | mean (average of window vectors)
  center   mean subtraction before the cosine, as in the SENSE paper

The setting with the best MRR on the dev split, pooled over the four noise
conditions, becomes "SENSE" in every later stage.  This is the same selection
budget and the same split CART's hyperparameters were tuned on
(03_tune_cart.py), so neither system sees test queries during selection.
Every variant is also scored on test, for the sensitivity table in the report.

Output: results/sense_tuning.json
"""
import argparse, itertools, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from cart.config import DATA, RESULTS, RUNS
from cart.data import read_jsonl
from cart.sense import WINDOWS, TextEncoder, load_sense_index


def variants():
    for w in WINDOWS:
        pools = ["max"] if w == "whole" else ["max", "mean"]
        for p, c in itertools.product(pools, [False, True]):
            yield {"window": w, "pooling": p, "center": c}


def vname(v):
    return f"{v['window']}-{v['pooling']}" + ("-center" if v["center"] else "")


def rank_metrics(S, gold):
    g = S[np.arange(len(gold)), gold]
    rank = (S > g[:, None]).sum(1)
    return {"mrr": round(float(np.mean(1.0 / (rank + 1))), 4),
            "recall@1": round(float(np.mean(rank == 0)), 4),
            "recall@10": round(float(np.mean(rank < 10)), 4)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["clean", "snr5", "snr0", "snr-5"])
    ap.add_argument("--out", default=str(RESULTS / "sense_tuning.json"))
    a = ap.parse_args()

    qs_all = read_jsonl(DATA / "queries.jsonl")
    text = TextEncoder()
    qvec = text.encode([q["question"] for q in qs_all])
    q_mean = qvec[[q["split"] == "dev" for q in qs_all]].mean(0)

    out = {"dev": {}, "test": {}, "encode_cost": {}}
    for cond in a.conditions:
        path = RUNS / "sense" / f"{cond}.npz"
        if not path.exists():
            print(f"[{cond}] no embeddings, skipping", flush=True)
            continue
        z = np.load(path)
        out["encode_cost"][cond] = {**json.loads(str(z["timing"])),
                                    "n_vectors": {k: int(len(z[f"owner_{k}"])) for k in WINDOWS}}
        out["dev"][cond], out["test"][cond] = {}, {}
        for v in variants():
            idx = load_sense_index(path, v["window"], v["pooling"], v["center"], q_mean)
            pos = {d: i for i, d in enumerate(idx.doc_ids)}
            for split in ("dev", "test"):
                sel = [i for i, q in enumerate(qs_all)
                       if q["split"] == split and q["gold_doc_id"] in pos]
                S = np.stack([idx.scores_from_qvec(qvec[i]) for i in sel])
                gold = np.array([pos[qs_all[i]["gold_doc_id"]] for i in sel])
                out[split][cond][vname(v)] = rank_metrics(S, gold)
            print(f"[{cond}] {vname(v):22s} dev MRR={out['dev'][cond][vname(v)]['mrr']:.4f}  "
                  f"test MRR={out['test'][cond][vname(v)]['mrr']:.4f}", flush=True)

    conds = list(out["dev"])
    pooled = {vname(v): float(np.mean([out["dev"][c][vname(v)]["mrr"] for c in conds]))
              for v in variants()}
    best = max(variants(), key=lambda v: pooled[vname(v)])
    out["pooled_dev_mrr"] = {k: round(x, 4) for k, x in pooled.items()}
    out["best"] = best
    out["best_name"] = vname(best)
    print("best on dev (pooled):", vname(best), round(pooled[vname(best)], 4))
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("wrote", a.out)
