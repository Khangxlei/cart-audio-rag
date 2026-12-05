"""Check the chunked long-input attention in cart/sense.py against the stock
implementation, and that the longest passage fits in GPU memory."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from cart import audio as A
from cart import sense as S
from cart.config import DATA
from cart.data import read_jsonl

corpus = read_jsonl(DATA / "corpus.jsonl")
enc = S.SenseEncoder()
mid = min(corpus, key=lambda c: abs(c["duration"] - 90))
x = A.load(DATA.parent / mid["audio"])

S.LONG_FRAMES = 10 ** 9                      # stock path
ref = enc.embed(x)[0]
S.LONG_FRAMES = 0                            # chunked path for everything
S.Q_CHUNK = 512
new = enc.embed(x)[0]
print(f"{mid['duration']} s passage: cos(stock, chunked) = {float(ref @ new):.7f}, "
      f"max abs diff = {np.abs(ref - new).max():.2e}", flush=True)
assert float(ref @ new) > 0.9999

S.LONG_FRAMES, S.Q_CHUNK = 4000, 1024
for c in sorted(corpus, key=lambda c: -c["duration"])[:3]:
    x = A.load(DATA.parent / c["audio"])
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    e = enc.embed(x)
    print(f"{c['duration']} s passage: ok, norm {np.linalg.norm(e):.4f}, {time.time()-t0:.1f}s, "
          f"peak GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
print("LONG CHECK OK")
