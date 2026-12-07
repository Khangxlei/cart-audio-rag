"""CPU-only tests for CART's pure functions.

They need the packages in requirements.txt but no data, GPU or model download:
pronunciations are supplied by a small table instead of the G2P model.

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from cart.asr import ASRResult, ASRWord, normalize, tokenize
from cart.config import CARTConfig
from cart.index import BM25Index, Document, content_terms
from cart.metrics import exact_match, paired_bootstrap_p, retrieval_metrics, token_f1
from cart.phonetics import phonetic_similarity
from cart.qa import render_context
from cart.retrieval import make_retriever

PHONES = {
    "cell": ("S", "EH", "L"),
    "sail": ("S", "EY", "L"),
    "sale": ("S", "EY", "L"),
    "table": ("T", "EY", "B", "AH", "L"),
    "lorenz": ("L", "AO", "R", "EH", "N", "Z"),
    "lawrence": ("L", "AO", "R", "AH", "N", "S"),
}


def g2p(term):
    return PHONES.get(term, ())


def asr_result(doc_id, text, low=None, conf=0.9):
    """An ASRResult whose words in `low` are low-confidence with the given alternatives."""
    low = low or {}
    words = [ASRWord(w, 0.0, 0.0, 0.4 if w in low else 0.99, list(low.get(w, [])))
             for w in tokenize(text)]
    return ASRResult(doc_id, "clean", text, words, [], conf)


class Tokenizing(unittest.TestCase):
    def test_normalize_strips_case_and_punctuation(self):
        self.assertEqual(normalize("Lorenz,"), "lorenz")
        self.assertEqual(tokenize("Dr. O'Neil's 2.06"), ["dr", "o'neil's", "206"])

    def test_content_terms_drop_stopwords_and_single_characters(self):
        self.assertEqual(content_terms(tokenize("What is the x of a cell?")), ["cell"])


class Phonetics(unittest.TestCase):
    def test_reference_pairs(self):
        self.assertAlmostEqual(phonetic_similarity(PHONES["cell"], PHONES["sail"]), 0.84, places=2)
        self.assertAlmostEqual(phonetic_similarity(PHONES["cell"], PHONES["table"]), 0.43, places=2)

    def test_identity_and_symmetry(self):
        a, b = PHONES["cell"], PHONES["table"]
        self.assertEqual(phonetic_similarity(a, a), 1.0)
        self.assertAlmostEqual(phonetic_similarity(a, b), phonetic_similarity(b, a))


class Bm25(unittest.TestCase):
    def setUp(self):
        base = ["the", "cell", "membrane"]
        self.docs = [Document("plain", base),
                     Document("expanded", base, alt_tokens=["sail", "sale", "seal", "shell"]),
                     Document("other", ["the", "sail", "membrane"])]
        self.index = BM25Index(self.docs, alpha=0.5)

    def test_expansion_does_not_change_document_length(self):
        self.assertEqual(self.index.dl[0], self.index.dl[1])
        s = self.index.score(["cell"])
        self.assertAlmostEqual(float(s[0]), float(s[1]), places=6)

    def test_alternative_posting_scores_below_a_transcript_match(self):
        s = self.index.score(["sail"])
        self.assertEqual(float(s[0]), 0.0)
        self.assertGreater(float(s[1]), 0.0)
        self.assertGreater(float(s[2]), float(s[1]))


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.corpus = [{"doc_id": d} for d in ("alt", "sound", "exact", "both")]
        self.asr = {
            # "lawrence" is uncertain and a competing beam proposed "lorenz"
            "alt": asr_result("alt", "the lawrence attractor is chaotic", {"lawrence": ["lorenz"]}),
            # "lawrence" is uncertain with no alternative: only sound can reach it
            "sound": asr_result("sound", "the lawrence system was studied", {"lawrence": []}),
            "exact": asr_result("exact", "the lorenz equations are simple"),
            # contains the query term and an uncertain sound-alike
            "both": asr_result("both", "lorenz wrote to lawrence", {"lawrence": []}),
        }
        self.cfg = CARTConfig(tau=0.8, lam=2.0, alpha=0.5, theta=0.55)

    def scores(self, mode, cfg=None):
        ret = make_retriever(mode, self.corpus, self.asr, mode, cfg or self.cfg, g2p)
        return dict(zip(ret.bm25.doc_ids, ret.scores("lorenz").tolist()))

    def test_transcript_only_search_misses_the_mistranscribed_passages(self):
        s = self.scores("1best")
        self.assertEqual((s["alt"], s["sound"]), (0.0, 0.0))
        self.assertGreater(s["exact"], 0.0)

    def test_cart_reaches_them_through_alternatives_and_sound(self):
        s = self.scores("cart")
        self.assertGreater(s["alt"], 0.0)
        self.assertGreater(s["sound"], 0.0)
        self.assertGreater(s["exact"], s["sound"])

    def test_sound_match_is_scaled_by_passage_uncertainty(self):
        gated = self.scores("cart")["sound"]
        ungated = self.scores("cart", replace(self.cfg, confidence_gate=False))["sound"]
        self.assertGreater(ungated, 0.0)
        self.assertAlmostEqual(gated, ungated * (1 - 0.9), places=5)
        self.asr["sound"].mean_conf = 1.0
        self.assertEqual(self.scores("cart")["sound"], 0.0)

    def test_sound_fallback_is_suppressed_where_the_transcript_has_the_term(self):
        with_sound = self.scores("cart")["both"]
        without = self.scores("cart", replace(self.cfg, use_phonetic=False))["both"]
        self.assertAlmostEqual(with_sound, without, places=6)


class AlternativeContext(unittest.TestCase):
    TEXT = "The Lawrence attractor, discovered in 1963, has a dimension of 2.06."

    def test_plain_is_the_recognizer_text(self):
        self.assertEqual(render_context(asr_result("d", self.TEXT), "plain"), self.TEXT)

    def test_alternatives_are_inserted_into_the_original_text(self):
        r = asr_result("d", self.TEXT, {"lawrence": ["lorenz"]})
        self.assertEqual(render_context(r, "alt", tau=0.8),
                         "The {Lawrence|Lorenz} attractor, discovered in 1963, has a dimension of 2.06.")

    def test_no_uncertain_word_means_no_change(self):
        r = asr_result("d", self.TEXT)
        self.assertEqual(render_context(r, "alt", tau=0.8), self.TEXT)


class Metrics(unittest.TestCase):
    def test_answer_metrics_use_squad_normalization(self):
        self.assertEqual(exact_match("The Lorenz attractor.", ["lorenz attractor"]), 1.0)
        self.assertAlmostEqual(token_f1("John Fox", ["Fox"]), 2 / 3)
        self.assertEqual(token_f1("", ["Fox"]), 0.0)

    def test_retrieval_metrics(self):
        ranked = [[("a", 2.0), ("b", 1.0)], [("b", 2.0), ("a", 1.0)], [("b", 2.0), ("c", 1.0)]]
        m = retrieval_metrics(ranked, ["a", "a", "a"])
        self.assertAlmostEqual(m["mrr"], 0.5, places=4)
        self.assertAlmostEqual(m["recall@1"], 1 / 3, places=4)
        self.assertAlmostEqual(m["recall@5"], 2 / 3, places=4)
        self.assertAlmostEqual(m["ndcg@10"], (1 + 1 / np.log2(3)) / 3, places=4)

    def test_paired_bootstrap(self):
        x = np.linspace(0.0, 1.0, 200)
        self.assertEqual(paired_bootstrap_p(x, x), 1.0)
        self.assertLess(paired_bootstrap_p(x + 0.2, x), 0.05)


if __name__ == "__main__":
    unittest.main()
