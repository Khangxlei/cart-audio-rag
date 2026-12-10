"""Check the reported passage aggregation comparison from saved top tens.

Run with NumPy. No model weights, network access or GPU are required.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def check(ok, error):
    if not ok:
        raise ValueError(error)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def ranking(item, gold, context):
    docs, scores = zip(*item["top10"])
    check(len(docs) == len(set(docs)) == 10, context + " duplicate or missing passages")
    check(all(math.isfinite(s) for s in scores) and sorted(scores, reverse=True) == list(scores),
          context + " invalid score or order")
    rank = 1 + docs.index(gold) if gold in docs else None
    check(rank == item["rank_in_top10"], context + " incorrect gold rank")
    return docs, scores, rank or math.inf


def read_ranks(cond, methods, n, audit, expected_labels):
    name = f"{cond}_rankings.jsonl"
    ref, rows = read_jsonl(HERE.parent / name), read_jsonl(HERE / name)
    labels = [(r["qid"], r["gold_doc_id"]) for r in rows]
    check(len(ref) == len(rows) == n and len({q for q, _ in labels}) == n, cond + " query count")
    check(expected_labels is None or labels == expected_labels, cond + " mismatched labels")
    ranks = np.empty((len(methods), n))
    worst = 0.0
    for i, (old, row) in enumerate(zip(ref, rows)):
        tag = f"{cond} {row['qid']}"
        check(labels[i] == (old["qid"], old["gold_doc_id"]), tag + " question or label changed")
        gold = row["gold_doc_id"]
        ids, vals, _ = ranking(old, gold, tag)
        for j, method in enumerate(methods):
            docs, scores, ranks[j, i] = ranking(row[method], gold, tag + " " + method)
            if method == "max":
                check(docs == ids, tag + " original Max order changed")
                worst = max(worst, max(abs(a - b) for a, b in zip(scores, vals)))
    check(worst <= 1e-4 and abs(worst - audit["max_score_error"]) < 1e-10,
          cond + " original Max score check failed")
    check(audit["top10_order_changes"] == audit["gold_rank_changes"] == 0, cond + " audit changed")
    return ranks, labels


def compute(ranks, source):
    rr = 1 / ranks
    rng = np.random.default_rng(source["bootstrap_seed"])
    n = rr.shape[1]
    draws = rng.integers(0, n, (source["bootstrap_draws"], n))
    boots = np.vstack([v[draws].mean(axis=1) for v in rr])
    for j, r in enumerate(ranks):
        diff = rr[j] - rr[0]
        lo, hi = np.quantile(boots[j], [0.025, 0.975])
        dl, dh = np.quantile(boots[j] - boots[0], [0.025, 0.975])
        stats = dict(n_queries=n, mrr_10=rr[j].mean(), mrr_lo=lo, mrr_hi=hi,
                     ndcg_10=(1 / np.log2(1 + r)).mean(), delta_vs_max=diff.mean(),
                     delta_lo=dl, delta_hi=dh, wins=(diff > 0).sum(),
                     ties=(diff == 0).sum(), losses=(diff < 0).sum())
        for k in (1, 3, 5, 10):
            stats[f"hits_{k}"] = (r <= k).sum()
            stats[f"recall_{k}"] = (r <= k).mean()
        yield stats


def main():
    spec = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    source = spec["source"]
    check(source == json.loads((HERE.parent / "protocol.json").read_text(encoding="utf-8")),
          "Mismatched source experiment")
    methods = spec["methods"]
    check(methods == ["max", "mean", "top2_mean"], "Unexpected methods")
    audits = {a["condition"]: a for a in json.loads((HERE / "audit.json").read_text(encoding="utf-8"))}
    with (HERE / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r["condition"], r["method"]): r for r in rows}
    check(len(rows) == len(lookup) == 12, "Missing or repeated results")
    labels = None
    for cond in source["conditions"]:
        ranks, labels = read_ranks(cond, methods, source["n_queries"], audits[cond], labels)
        for method, stats in zip(methods, compute(ranks, source)):
            for key, value in stats.items():
                check(abs(value - float(lookup[cond, method][key])) < 5.01e-9,
                      f"{cond} {method} {key} disagrees with saved rankings")
            print(f"{cond:6} {method:10} MRR@10 {stats['mrr_10']:.4f}   Recall@10 {stats['recall_10']:.4f}")
    print("Verified all 12 rows and all original Max top-ten lists.")


if __name__ == "__main__":
    main()
