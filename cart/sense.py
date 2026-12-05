"""SENSE: transcription-free speech-to-text retrieval baseline.

SENSE (Mdhaffar et al., ASRU 2025, arXiv:2509.12093) is a w2v-BERT 2.0 speech
encoder with attention pooling, distilled so that the embedding of an utterance
matches the BGE-M3 embedding of its transcript.  Speech and text therefore live
in one space, and a *text* question can be matched directly against *audio*
passages with no recognizer in the loop.  That makes it the natural
state-of-the-art counterpart to CART, which works entirely on ASR output.

The released checkpoint (`LIA-AvignonUniversity/SENSE`, the SpeechBrain recipe
`recipes/CommonVoice/SENSE`) is used as is: no fine-tuning on Spoken-SQuAD.
Questions are embedded with the teacher, BGE-M3 (dense CLS vector,
L2-normalised), exactly as the recipe computes its training targets.

SENSE was trained on Common Voice clips of a few seconds, while a Spoken-SQuAD
passage averages 61 s (max 305 s).  Passages are therefore embedded both whole
and as overlapping fixed-length windows; how the windows are pooled is chosen
on the dev split (scripts/09_tune_sense.py), the same budget CART gets.
"""
from __future__ import annotations

import numpy as np

SENSE_MODEL = "LIA-AvignonUniversity/SENSE"
TEXT_MODEL = "BAAI/bge-m3"
SR = 16000

# (window seconds, hop seconds).  "whole" = one embedding per passage.
WINDOWS = {"whole": None, "w10": (10.0, 5.0), "w20": (20.0, 10.0), "w30": (30.0, 15.0)}


LONG_FRAMES = 4000     # ~80 s of encoder frames; above this use chunked attention
Q_CHUNK = 1024


def _patch_long_attention():
    """Make w2v-BERT's relative_key self-attention fit multi-minute inputs.

    The stock forward materialises a (T, T, head_dim) position tensor, about
    60 GB for a 5-minute passage, which no GPU here holds and which exhausted
    96 GB of host RAM on the CPU fallback.  The position term only takes
    left+right+1 = 73 distinct values, and softmax is row-wise, so the same
    attention can be computed exactly one block of query rows at a time:

        rel[l, r] = q_l . E[clamp(r - l) + left]  ->  gather from q @ E^T

    Inputs up to LONG_FRAMES use the untouched stock code, so every window
    embedding is bit-for-bit what the released model computes; only long
    whole-passage inputs take this path (same math, different summation order).
    """
    import math
    import torch
    from transformers.models.wav2vec2_bert import modeling_wav2vec2_bert as M

    cls = M.Wav2Vec2BertSelfAttention
    if getattr(cls, "_cart_patched", False):
        return
    stock = cls.forward

    def forward(self, hidden_states, attention_mask=None, relative_position_embeddings=None,
                output_attentions=False):
        b, T, _ = hidden_states.size()
        if self.position_embeddings_type != "relative_key" or T <= LONG_FRAMES or output_attentions:
            return stock(self, hidden_states, attention_mask, relative_position_embeddings,
                         output_attentions)
        h, d = self.num_heads, self.head_size
        q = self.linear_q(hidden_states).view(b, T, h, d).transpose(1, 2)
        k = self.linear_k(hidden_states).view(b, T, h, d).transpose(1, 2)
        v = self.linear_v(hidden_states).view(b, T, h, d).transpose(1, 2)
        E = self.distance_embedding.weight.to(q.dtype)              # (73, d)
        L, R = self.left_max_position_embeddings, self.right_max_position_embeddings
        cols = torch.arange(T, device=q.device).view(1, -1)
        out = torch.empty_like(q)
        for s in range(0, T, Q_CHUNK):
            e = min(s + Q_CHUNK, T)
            qc = q[:, :, s:e]
            scores = torch.matmul(qc, k.transpose(-2, -1)) / math.sqrt(d)
            rows = torch.arange(s, e, device=q.device).view(-1, 1)
            idx = (torch.clamp(cols - rows, -L, R) + L).expand(b, h, e - s, T)
            rel = torch.gather(torch.matmul(qc, E.t()), -1, idx)
            scores = scores + rel / math.sqrt(d)
            if attention_mask is not None:
                scores = scores + attention_mask[..., s:e, :]
            out[:, :, s:e] = torch.matmul(torch.softmax(scores, dim=-1), v)
            del scores, rel, idx
        out = out.transpose(1, 2).reshape(b, T, h * d)
        return self.linear_out(out), None

    cls.forward = forward
    cls._cart_patched = True


def window_starts(n: int, win: int, hop: int) -> list[int]:
    """Window start offsets covering [0, n).  The last window is aligned to the
    end of the signal so that every window has exactly `win` samples: SENSE's
    attention pooling has no padding mask, so padded batches would leak
    padding frames into the embedding."""
    if n <= win:
        return [0]
    starts = list(range(0, n - win + 1, hop))
    if starts[-1] + win < n:
        starts.append(n - win)
    return starts


class SenseEncoder:
    """Speech side: waveform -> L2-normalised 1024-d SENSE embedding(s)."""

    def __init__(self, device: str = "cuda", model_name: str = SENSE_MODEL):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        _patch_long_attention()
        self.torch = torch
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device).eval()

    def _embed_batch(self, chunks: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        # all chunks in a batch have the same length (see window_starts), so no
        # padding is introduced and the attention mask is all ones
        inp = self.fe(chunks, sampling_rate=SR, return_tensors="pt", padding=True)
        with torch.inference_mode():
            e = self.model(**{k: v.to(self.device) for k, v in inp.items()}).embeddings
        return e.float().cpu().numpy()

    def embed(self, x: np.ndarray, window=None, batch_size: int = 16) -> np.ndarray:
        """Return (n_windows, 1024).  window=None embeds the whole signal."""
        if window is None:
            return self._embed_batch([x])
        win, hop = int(window[0] * SR), int(window[1] * SR)
        chunks = [x[s:s + win] for s in window_starts(len(x), win, hop)]
        out = [self._embed_batch(chunks[i:i + batch_size])
               for i in range(0, len(chunks), batch_size)]
        return np.concatenate(out, axis=0)


class TextEncoder:
    """Text side: BGE-M3 dense embeddings (the SENSE teacher)."""

    def __init__(self, device: str = "cuda", model_name: str = TEXT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.m = SentenceTransformer(model_name, device=device)

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        return self.m.encode(list(texts), batch_size=batch_size, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


class SenseIndex:
    """Passage embeddings for one condition and one window setting.

    pooling
      max    score = max over a passage's windows of cos(q, window)
      mean   one vector per passage = mean of its window embeddings
    center
      subtract the collection mean from passage vectors and the (dev) query
      mean from query vectors before the cosine -- the "mean subtraction" the
      SENSE paper applies before retrieval.  Removes the shared direction that
      every speech embedding carries, which otherwise compresses all scores.
    """

    def __init__(self, doc_ids, emb: np.ndarray, owner: np.ndarray, pooling="max",
                 center=False, q_mean=None):
        self.doc_ids = list(doc_ids)
        self.pooling = pooling
        n = len(self.doc_ids)
        if pooling == "mean":
            pooled = np.zeros((n, emb.shape[1]), dtype=np.float32)
            np.add.at(pooled, owner, emb)
            emb, owner = _unit(pooled), np.arange(n)
        self.owner = owner
        self.center = center
        self.d_mean = emb.mean(0) if center else None
        self.q_mean = q_mean if center else None
        self.emb = _unit(emb - self.d_mean) if center else emb.astype(np.float32)

    def scores_from_qvec(self, q: np.ndarray) -> np.ndarray:
        if self.center and self.q_mean is not None:
            q = _unit(q - self.q_mean)
        s = self.emb @ q
        if self.pooling == "max":
            out = np.full(len(self.doc_ids), -np.inf, dtype=np.float32)
            np.maximum.at(out, self.owner, s)
            return out
        return s.astype(np.float32)


class SenseRetriever:
    """Text question -> BGE-M3 -> cosine against SENSE passage embeddings.

    Same interface as the other retrievers (`scores`, `search`), so it slots
    into evaluate_systems and the QA stage unchanged.  Query encoding happens
    inside `scores`, so ms/query is measured the same way as dense_1best.
    """

    def __init__(self, name, index: SenseIndex, text: TextEncoder, corpus_ids=None):
        self.name = name
        self.index = index
        self.text = text
        self.doc_ids = index.doc_ids
        if corpus_ids is not None and list(corpus_ids) != self.doc_ids:
            # restrict / reorder to the evaluated corpus
            pos = {d: i for i, d in enumerate(self.doc_ids)}
            self._sel = np.array([pos[d] for d in corpus_ids])
            self.doc_ids = list(corpus_ids)
        else:
            self._sel = None

    def scores(self, question: str) -> np.ndarray:
        q = self.text.encode([question])[0]
        s = self.index.scores_from_qvec(q)
        return s if self._sel is None else s[self._sel]

    def search(self, question: str, topk: int = 10):
        s = self.scores(question)
        k = min(topk, len(s))
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return [(self.doc_ids[i], float(s[i])) for i in idx]


def load_sense_index(path, window: str, pooling: str, center: bool, q_mean=None) -> SenseIndex:
    """Load runs/sense/<condition>.npz written by scripts/08_sense_embed.py."""
    z = np.load(path, allow_pickle=False)
    return SenseIndex(z["doc_ids"].tolist(), z[f"emb_{window}"], z[f"owner_{window}"],
                      pooling=pooling if window != "whole" else "max",
                      center=center, q_mean=q_mean)


def sense_query_mean(text: TextEncoder, queries) -> np.ndarray:
    """Mean BGE-M3 query vector over the *dev* questions (never test)."""
    return text.encode([q["question"] for q in queries if q["split"] == "dev"]).mean(0)
