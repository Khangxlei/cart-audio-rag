"""Check that the browser scorer (docs/cart.js) agrees with the Python scorer.

The demo page states that cart.js is a port of cart/index.py, cart/retrieval.py
and cart/phonetics.py. This script scores every demo question against every
shipped passage with both implementations and compares the results.

Both sides read docs/demo_data.json, including its precomputed phoneme strings,
so no speech or grapheme-to-phoneme model is needed. The file does not carry
the full beam hypotheses, so the N-best baseline is built on both sides from
the per-word alternatives it does carry.

    python scripts/check_demo_port.py      # needs numpy and node; no GPU

Exits non-zero if the two implementations disagree.
"""
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from cart.asr import ASRResult, ASRWord, tokenize
from cart.config import CARTConfig
from cart.index import STOPWORDS, content_terms
from cart.retrieval import make_retriever

DOCS = ROOT / "docs"
SCORE_TOL = 1e-3      # the Python scores in float32, the browser in float64

# Mirrors the unpacking in docs/demo.js, then scores with docs/cart.js.
JS_HARNESS = r"""
const fs = require('fs'), path = require('path');
const docs = process.argv[1];
const win = {};
new Function('window', fs.readFileSync(path.join(docs, 'cart.js'), 'utf8'))(win);
const CART = win.CART;
const d = JSON.parse(fs.readFileSync(path.join(docs, 'demo_data.json'), 'utf8'));
function expand(b) {
  const toks = b.t ? b.t.split(' ') : [], alts = b.a || {};
  return { words: toks.map((w, i) => alts[i] ? [w, (b.p[i] || 0) / 100, alts[i]] : [w, (b.p[i] || 0) / 100]),
           conf: b.c };
}
d.conditions = d.conditions || ['clean'];
d.docs = d.docs.map(x => {
  const conds = {};
  if (x.cond) Object.keys(x.cond).forEach(k => { conds[k] = expand(x.cond[k]); });
  else conds[d.conditions[0]] = expand(x);
  return { id: x.id, conds: conds };
});
d.stopset = Object.create(null);
(d.stopwords || []).forEach(w => { d.stopset[w] = 1; });
const base = Object.assign({ use_phonetic: true }, d.config);
const systems = { '1best': ['1best', true], 'nbest_uniform': ['nbest_uniform', true],
                  'cart': ['cart', true], 'cart_no_gate': ['cart', false] };
const out = { conditions: d.conditions, results: {} };
for (const cond of d.conditions) {
  out.results[cond] = {};
  for (const name in systems) {
    const cfg = Object.assign({}, base, { confidence_gate: systems[name][1] });
    const ret = CART.buildRetriever(d, cond, systems[name][0], cfg);
    out.results[cond][name] = d.queries.map(q => {
      const sc = CART.score(ret, q.q, d);
      return { terms: sc.terms, scores: Array.from(sc.total) };
    });
  }
}
process.stdout.write(JSON.stringify(out));
"""


def unpack(block):
    toks = block["t"].split(" ") if block.get("t") else []
    alts = block.get("a") or {}
    words = [ASRWord(w, 0.0, 0.0, (block["p"][i] or 0) / 100, list(alts.get(str(i), [])))
             for i, w in enumerate(toks)]
    return words, block["c"]


def gold_rank(scores, gold):
    """1-based rank of `gold`; ties go to the lower index, as in cart.js."""
    s = np.asarray(scores, dtype=np.float64)
    return int((s > s[gold]).sum() + (s[:gold] == s[gold]).sum()) + 1


def main():
    node = shutil.which("node")
    if node is None:
        sys.exit("node was not found on PATH; it is needed to run docs/cart.js")
    data = json.loads((DOCS / "demo_data.json").read_text(encoding="utf-8"))
    conditions = data.get("conditions") or ["clean"]
    queries = data["queries"]
    phones = data["phones"]
    g2p = lambda term: tuple(phones.get(term, ()))

    problems = []
    if sorted(data.get("stopwords", [])) != sorted(STOPWORDS):
        problems.append("stopword list in demo_data.json differs from cart/index.py")

    js = json.loads(subprocess.run([node, "-e", JS_HARNESS, str(DOCS)], check=True,
                                   capture_output=True, encoding="utf-8").stdout)

    c = data["config"]
    cfg = CARTConfig(tau=c["tau"], lam=c["lam"], alpha=c["alpha"], theta=c["theta"],
                     max_alts=c["max_alts"], bm25_k1=data["bm25"]["k1"], bm25_b=data["bm25"]["b"])
    systems = {"1best": ("1best", cfg), "nbest_uniform": ("nbest_uniform", cfg),
               "cart": ("cart", cfg), "cart_no_gate": ("cart", replace(cfg, confidence_gate=False))}

    print(f"{len(data['docs'])} passages, {len(queries)} questions, conditions: {', '.join(conditions)}")
    for cond in conditions:
        corpus, asr = [], {}
        for d in data["docs"]:
            block = d["cond"][cond] if "cond" in d else d
            words, conf = unpack(block)
            every_alt = " ".join(a for w in words for a in w.alts)
            corpus.append({"doc_id": d["id"]})
            asr[d["id"]] = ASRResult(d["id"], cond, "", words, [every_alt], conf)
        index_of = {doc["doc_id"]: i for i, doc in enumerate(corpus)}

        for name, (mode, system_cfg) in systems.items():
            ret = make_retriever(name, corpus, asr, mode, system_cfg, g2p)
            worst, rank_diffs = 0.0, 0
            for q, jq in zip(queries, js["results"][cond][name]):
                py_terms = content_terms(tokenize(q["q"]))
                if py_terms != jq["terms"]:
                    problems.append(f"[{cond}/{name}] query terms differ for {q['q']!a}: "
                                    f"python {py_terms} / browser {jq['terms']}")
                py = ret.scores(q["q"]).astype(np.float64)
                br = np.asarray(jq["scores"], dtype=np.float64)
                diff = float(np.abs(py - br).max())
                worst = max(worst, diff)
                gold = index_of[q["gold"]]
                r_py, r_br = gold_rank(py, gold), gold_rank(br, gold)
                if r_py != r_br:
                    rank_diffs += 1
                    problems.append(f"[{cond}/{name}] answer rank differs for {q['q']!a}: "
                                    f"python {r_py} / browser {r_br}")
                elif diff > SCORE_TOL:
                    problems.append(f"[{cond}/{name}] scores differ by {diff:.4f} for {q['q']!a}")
            print(f"  {cond:8s} {name:14s} max score difference {worst:.2e}, "
                  f"answer ranks differing: {rank_diffs}/{len(queries)}")

    if problems:
        print(f"\n{len(problems)} difference(s) between cart.js and the Python scorer:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\ncart.js and the Python scorer agree on the shipped demo data.")


if __name__ == "__main__":
    main()
