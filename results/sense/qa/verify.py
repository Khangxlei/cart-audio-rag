"""Run from a CART checkout with the SENSE retrieval files and NumPy."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from cart import metrics

CONDS = ("clean", "snr0", "snr-5")
SAMPLE = "ca5bcfbcc386a31f5e15ae2675f4c7c16c2a2ab56620d20663a5ee608f9c0369"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def rows(p):
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def avg(x):
    return round(float(np.mean(x)), 4)


def main():
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    cfg = protocol["settings"]
    qa = json.loads((HERE / "qa.json").read_text(encoding="utf-8"))
    with (HERE / "summary.csv").open(encoding="utf-8", newline="") as fh:
        table = list(csv.DictReader(fh))
    check([s["condition"] for s in table] == list(CONDS), "CSV conditions")
    check(set(qa["conditions"]) == set(CONDS), "QA conditions")
    check(qa["top_k"] == 3 and qa["reader"] == cfg["reader"], "Reader settings")
    check(cfg["test_count"] == 4021 and cfg["asr_source"] == "regenerated", "Run settings")
    indexes = sorted(np.random.default_rng(7).choice(4021, 400, replace=False))
    references = {}
    judge_misses = 0
    for c, summary in zip(CONDS, table):
        ranking = rows(HERE.parent / (c + "_rankings.jsonl"))
        predictions = rows(HERE / (c + "_predictions.jsonl"))
        check(len(ranking) == len({r["qid"] for r in ranking}) == 4021, c + " source")
        check(len(predictions) == 400, c + " predictions")
        ids = "\n".join(r["qid"] for r in predictions).encode()
        check(digest(ids) == SAMPLE == cfg["sample_ids_sha256"], c + " sample")
        triples, f1s, ems, judges, hit_scores, miss_scores = [], [], [], [], [], []
        for i, pred in zip(indexes, predictions):
            r = ranking[i]
            top = [doc for doc, score in r["top10"][:3]]
            q, gold = r["qid"], r["gold_doc_id"]
            hit = gold in top
            triples.append([q, gold, top])
            check([pred["qid"], pred["gold_doc_id"], pred["top3"]] == triples[-1], c + " ranking " + q)
            check(len(set(top)) == 3 and pred["hit"] is hit, c + " hit " + q)
            answer, refs = pred["prediction"], pred["references"]
            check(refs and references.setdefault(q, refs) == refs, c + " references " + q)
            f1, em = metrics.token_f1(answer, refs), metrics.exact_match(answer, refs)
            check(f1 == pred["f1"] and em == pred["em"], c + " score " + q)
            raw = pred["judge_response"].strip().upper()
            check(raw in {"CORRECT", "WRONG"}, c + " nonstandard verdict " + q)
            judge = float(raw == "CORRECT")
            check(pred["llm_judge"] == judge, c + " judge " + q)
            judge_misses += int(em == 1 and judge == 0)
            f1s.append(f1)
            ems.append(em)
            judges.append(judge)
            (hit_scores if hit else miss_scores).append(f1)
        check(digest(json.dumps(triples, sort_keys=True).encode()) == cfg["top3_sha256"][c], c + " hash")
        check(len({d for _, _, top in triples for d in top}) == protocol["transcripts"][c]["n"], c + " coverage")
        mean, lo, hi = metrics.bootstrap_ci(f1s, n_boot=2000, seed=0)
        expected = dict(n=400, hits_at_3=len(hit_scores), recall_at_3=len(hit_scores)/400,
                        em=avg(ems), token_f1=mean, f1_low_95=lo, f1_high_95=hi,
                        llm_judge=avg(judges), f1_on_hit=avg(hit_scores), f1_on_miss=avg(miss_scores),
                        empty_answers=sum(not p["prediction"].strip() for p in predictions),
                        unexpected_verdicts=0)
        for key, value in expected.items():
            check(float(summary[key]) == value, f"{c} {key}")
        check(summary["asr_source"] == cfg["asr_source"], c + " ASR source")
        score = dict(em=avg(ems), f1=mean, f1_ci=[lo, hi], llm_judge=avg(judges))
        check(qa["conditions"][c] == {"n_queries": 400, "systems": {"sense_max": score}}, c + " QA summary")
        print(f"{c:6}  hits {len(hit_scores)}/400  exact {int(sum(ems))}/400  F1 {mean:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"Verified 1,200 predictions. Judge rejected {judge_misses} normalized exact matches.")


if __name__ == "__main__":
    main()
