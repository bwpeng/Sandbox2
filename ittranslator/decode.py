"""Turn raw CRNN output into text via CTC greedy decoding.

CTC produces one prediction per input column. To recover the string we take the
most likely class in each column, collapse runs of repeated classes, then drop
the blank symbol (index 0). This is the standard greedy decoder; it is fast and
good enough for clear, single-line text.
"""

from __future__ import annotations

import numpy as np

from .config import Config


def greedy_decode(log_probs: np.ndarray, cfg: Config) -> list[str]:
    """Decode a ``(T, B, num_classes)`` array into ``B`` strings.

    Accepts either a numpy array or anything exposing ``.cpu().numpy()``.
    """
    if hasattr(log_probs, "detach"):
        log_probs = log_probs.detach().cpu().numpy()

    best = log_probs.argmax(axis=2)          # (T, B)
    idx_to_char = cfg.index_to_char()
    blank = cfg.blank_index

    results: list[str] = []
    timesteps, batch = best.shape
    for b in range(batch):
        prev = -1
        chars: list[str] = []
        for t in range(timesteps):
            cls = int(best[t, b])
            if cls != prev and cls != blank:
                chars.append(idx_to_char.get(cls, ""))
            prev = cls
        results.append("".join(chars))
    return results
