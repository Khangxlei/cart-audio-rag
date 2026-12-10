"""Recompute SENSE retrieval scores from the adjacent top-10 files using NumPy.

This checks saved rankings and metrics offline. It does not rerun the encoders.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# Ordered test IDs from the notebook. The manifest's query_hash also needs question text.
TEST_IDS = "27c4587273c91c884cdd4084f622b2bfb19a7e2378c7d03ab5134d5dc0e28c90"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rank_for(row, name, docs):
    tag = f"{name} / {row['qid']}"
    ids, scores = zip(*row["top10"])
    check(len(ids) == len(set(ids)) == 10, f"{tag}: expected ten different documents")
    check(np.isfinite(scores).all() and (np.diff(scores) <= 0).all(), f"{tag}: invalid scores")
    gold = row["gold_doc_id"]
    docs.update(ids)
    docs.add(gold)
    rank = ids.index(gold) + 1 if gold in ids else None
    check(rank == row["rank_in_top10"], f"{tag}: incorrect rank")
    check((1 / rank if rank else 0) == row["reciprocal_rank"], f"{tag}: incorrect reciprocal rank")
    return rank or np.inf


def metrics(ranks, spec):
    n = len(ranks)
    rr = 1 / ranks
    rng = np.random.default_rng(spec["bootstrap_seed"])
    samples = rng.integers(0, n, size=(spec["bootstrap_draws"], n))
    lo, hi = np.quantile(rr[samples].mean(axis=1), [0.025, 0.975])
    out = dict(n_queries=n, n_docs=spec["n_docs"], mrr=rr.mean(), mrr_ci_lo=lo, mrr_ci_hi=hi)
    out["ndcg@10"] = (1 / np.log2(ranks + 1)).mean()
    for k in (1, 5, 10):
        hits = int((ranks <= k).sum())
        out[f"hits@{k}"] = hits
        out[f"recall@{k}"] = hits / n
    return {k: round(float(v), 4) for k, v in out.items()}


def main():
    spec = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    with (ROOT / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = [row["condition"] for row in rows]
    check(names == spec["conditions"] == ["clean", "snr5", "snr0", "snr-5"], "Unexpected conditions")
    check(spec["top_k"] == 10 and spec["n_queries"] == 4021, "Unexpected protocol")
    docs, gold = set(), None
    for name, row in zip(names, rows):
        with (ROOT / f"{name}_rankings.jsonl").open(encoding="utf-8") as stream:
            data = [json.loads(line) for line in stream]
        ids = "\n".join(q["qid"] for q in data)
        check(hashlib.sha256(ids.encode()).hexdigest() == TEST_IDS, f"{name}: test IDs differ")
        labels = [q["gold_doc_id"] for q in data]
        check(gold is None or labels == gold, f"{name}: gold passages differ")
        gold = labels
        ranks = np.array([rank_for(q, name, docs) for q in data])
        saved = json.loads((ROOT / f"{name}_metrics.json").read_text(encoding="utf-8"))
        check(saved["condition"] == name, f"{name}: incorrect condition in JSON")
        expected = metrics(ranks, spec)
        expected["windows"] = int(rows[0]["windows"])  # Only the encoders can verify this count.
        for key, value in expected.items():
            check(saved[key] == float(row[key]) == value, f"{name}: {key} should equal {value}")
        print(f"{name:6}  MRR@10 {expected['mrr']:.4f}  ({len(data)} queries)")
    # The four rankings together cover the full corpus for this run.
    digest = hashlib.sha256(json.dumps(sorted(docs)).encode()).hexdigest()
    check(len(docs) == spec["n_docs"] and digest == spec["doc_hash"], "Corpus IDs differ")
    print("Verified all four conditions against the summary and per-condition metrics.")


if __name__ == "__main__":
    main()
