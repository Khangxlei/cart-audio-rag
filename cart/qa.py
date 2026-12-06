"""Downstream reader: answer generation over retrieved audio segments.

Two context formats are compared, which is the proposal's
"Alternative-Context Generation" component:

* ``plain``  -- the 1-best transcript of each retrieved segment.
* ``alt``    -- the same transcript, but every low-confidence word is annotated
                inline with the spellings the other beams proposed, e.g.
                ``{cell|sail|shell}``, so the reader can recover from a
                mistranscription instead of being misled by it.

Both styles start from Whisper's original text (casing, punctuation, numbers),
so the annotations are the only difference between them.
"""
from __future__ import annotations

import difflib
import re

import torch

from .asr import normalize

ANSWER_RE = re.compile(r"(?i)\banswer\s*:\s*")

SYSTEM = (
    "You answer questions about automatic transcripts of spoken recordings. "
    "The transcripts contain recognition errors. Answer with the shortest exact "
    "span from the transcript that answers the question - a few words at most. "
    "Do not explain.\n"
    "A token written as {a|b|c} means the recognizer was unsure and these are "
    "the competing spellings. Choose the single spelling that is most likely "
    "correct and write only that word. Never copy the braces, the bars, or more "
    "than one alternative. Example: transcript `the {filo|philo} of byzantium` "
    "-> answer `Philo of Byzantium`."
)

# `a [or b, c]` / `{a|b|c}` left in an answer is a formatting failure; fall back
# to the 1-best spelling so the alternative-context condition is never penalised
# relative to plain context by formatting alone.
_ALT_BRACE = re.compile(r"\{([^{}|]+)(?:\|[^{}]*)?\}")
_ALT_BRACK = re.compile(r"\s*\[\s*or[^\]]*\]")


_EDGE = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)


def _match_case(ref: str, s: str) -> str:
    if len(ref) > 1 and ref.isupper():
        return s.upper()
    if ref[:1].isupper():
        return s[:1].upper() + s[1:]
    return s


def _concat_with_owners(parts: list[str]) -> tuple[str, list[int]]:
    owners: list[int] = []
    for i, p in enumerate(parts):
        owners.extend([i] * len(p))
    return "".join(parts), owners


def align_words_to_text(asr_result) -> tuple[list[str], dict[int, int]]:
    """Map each recognized word to the whitespace token of the original text
    that contains it.

    The word list is normalized (lowercase, punctuation stripped) and can split
    one text token into several words ("spin-off" -> spin, off; "9/11" -> 9,
    11), so the mapping aligns the normalized characters rather than words.
    Returns (text tokens, {word index -> token index}).
    """
    toks = asr_result.text.split()
    ct, t_own = _concat_with_owners([normalize(t) for t in toks])
    cw, w_own = _concat_with_owners([w.word for w in asr_result.words])
    if ct == cw:
        char_map = {k: k for k in range(len(cw))}
    else:
        char_map = {}
        sm = difflib.SequenceMatcher(a=cw, b=ct, autojunk=False)
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                char_map[blk.a + k] = blk.b + k
    mapping: dict[int, int] = {}
    for k, j in enumerate(w_own):
        if j not in mapping and k in char_map:
            mapping[j] = t_own[char_map[k]]
    return toks, mapping


def render_context(asr_result, style: str = "plain", tau: float = 0.6, max_alts: int = 3) -> str:
    """``plain``: Whisper's text as is.  ``alt``: the same text with every token
    that holds a word below ``tau`` written as ``{1best|alt1|alt2|...}``.

    Uncertain words inside one token share a brace group, alternatives take the
    token's capitalization, and an alternative that is only the token without
    its punctuation (``2000`` for ``$2.000``) is not shown.  With no uncertain
    words, ``alt`` returns the plain text (whitespace-normalized).
    """
    if style == "plain":
        return asr_result.text
    toks, mapping = align_words_to_text(asr_result)
    alts_by_tok: dict[int, list[str]] = {}
    for j, w in enumerate(asr_result.words):
        if w.prob < tau and w.alts and j in mapping:
            lst = alts_by_tok.setdefault(mapping[j], [])
            lst.extend(a for a in w.alts if a not in lst)
    out = []
    for i, t in enumerate(toks):
        if i in alts_by_tok:
            lead, core, trail = _EDGE.match(t).groups()
            core_norm = normalize(core)
            alts = [_match_case(core, a) for a in alts_by_tok[i] if a != core_norm][:max_alts]
            if alts:
                out.append(lead + "{" + "|".join([core, *alts]) + "}" + trail)
                continue
        out.append(t)
    return " ".join(out)


def build_prompt(question: str, contexts: list[str]) -> list[dict]:
    blocks = "\n\n".join(f"[Segment {i+1}]\n{c}" for i, c in enumerate(contexts))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{blocks}\n\nQuestion: {question}\nAnswer:"},
    ]


class Reader:
    def __init__(self, model_name: str, device: str = "cuda", max_new_tokens: int = 24):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        # Qwen2 overflows in fp16 (NaN logits -> "!!!!" output); bf16 is stable
        # on Ampere and newer, with fp32 as the fallback.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map=device)
        self.model.eval()
        self.device = device
        self.max_new_tokens = max_new_tokens
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

    @torch.inference_mode()
    def generate(self, chats: list[list[dict]], batch_size: int = 8) -> list[str]:
        outs = []
        for i in range(0, len(chats), batch_size):
            batch = chats[i: i + batch_size]
            texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                     for c in batch]
            enc = self.tok(texts, return_tensors="pt", padding=True,
                           truncation=True, max_length=3072).to(self.device)
            gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                      do_sample=False, temperature=None, top_p=None,
                                      pad_token_id=self.tok.pad_token_id)
            for j in range(len(batch)):
                new = gen[j][enc["input_ids"].shape[1]:]
                outs.append(clean_answer(self.tok.decode(new, skip_special_tokens=True)))
        return outs


def clean_answer(s: str) -> str:
    s = s.strip()
    s = ANSWER_RE.sub("", s)
    s = s.split("\n")[0].strip()
    s = _ALT_BRACE.sub(r"\1", s)
    s = _ALT_BRACK.sub("", s)
    s = s.strip(' "\'`.')
    return " ".join(s.split())


JUDGE_SYSTEM = (
    "You grade short answers. Reply with exactly one word: CORRECT if the "
    "predicted answer means the same as any reference answer, otherwise WRONG."
)


def judge_prompts(questions, preds, golds):
    out = []
    for q, p, g in zip(questions, preds, golds):
        refs = "; ".join(g)
        out.append([
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content":
                f"Question: {q}\nReference answer(s): {refs}\nPredicted answer: {p}\nVerdict:"},
        ])
    return out


def parse_verdicts(raw):
    return [1.0 if "correct" in r.lower() and "incorrect" not in r.lower() else 0.0 for r in raw]
