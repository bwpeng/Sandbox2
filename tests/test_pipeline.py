"""Lightweight tests for the image-text-translator pieces.

Run with:  python -m pytest tests/        (or)  python tests/test_pipeline.py

Tests that need optional heavy deps (torch) skip cleanly when they're absent,
so the core data/decoding/translation logic is always exercised.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from ittranslator.config import DEFAULT_CONFIG, Config
from ittranslator.decode import greedy_decode
from ittranslator.synth import render_sample, generate_dataset
from ittranslator.dataset import read_labels, load_image_array
from ittranslator.translator import translate


def test_config_charset_roundtrip():
    cfg = DEFAULT_CONFIG
    text = "Hello World 123"
    encoded = cfg.encode(text)
    assert all(1 <= i < cfg.num_classes for i in encoded)
    idx_to_char = cfg.index_to_char()
    decoded = "".join(idx_to_char[i] for i in encoded)
    assert decoded == text


def test_render_sample_shape():
    cfg = DEFAULT_CONFIG
    img = render_sample("STOP", cfg.image_width, cfg.image_height, random.Random(0))
    assert img.size == (cfg.image_width, cfg.image_height)
    assert img.mode == "L"


def test_generate_and_read_dataset(tmp_path=None):
    import tempfile
    cfg = DEFAULT_CONFIG
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        n = generate_dataset(d / "images", d / "labels.csv", count=5,
                             width=cfg.image_width, height=cfg.image_height, seed=1)
        assert n == 5
        rows = read_labels(d / "labels.csv")
        assert len(rows) == 5
        arr = load_image_array(d / "images" / rows[0][0], cfg)
        assert arr.shape == (cfg.image_height, cfg.image_width)
        assert -1.5 < float(arr.min()) and float(arr.max()) < 1.5


def test_greedy_decode_collapses_and_drops_blank():
    # 3-char alphabet: blank=0, 'a'=1, 'b'=2, 'c'=3
    cfg = Config(charset="abc")
    T, B, C = 6, 1, cfg.num_classes
    log_probs = np.full((T, B, C), -10.0, dtype=np.float32)
    # sequence of argmax classes: a a blank b b c  -> should decode to "abc"
    seq = [1, 1, 0, 2, 2, 3]
    for t, cls in enumerate(seq):
        log_probs[t, 0, cls] = 0.0
    assert greedy_decode(log_probs, cfg) == ["abc"]


def test_translator_offline_fallback():
    # Force the offline backend so the test never touches the network.
    result = translate("Hospital", target_language="es", prefer="offline")
    assert result.translated_text.lower() == "hospital"
    result2 = translate("Welcome", target_language="es", prefer="offline")
    assert result2.translated_text == "bienvenido"


def test_torch_model_forward_shapes():
    try:
        import torch  # noqa: F401
    except Exception:
        print("torch not installed; skipping model forward test")
        return
    from ittranslator.model import build_model
    cfg = DEFAULT_CONFIG
    model = build_model(cfg)
    x = torch.randn(2, cfg.channels, cfg.image_height, cfg.image_width)
    out = model(x)
    # (T, B, num_classes)
    assert out.shape[1] == 2
    assert out.shape[2] == cfg.num_classes
    assert out.shape[0] > 1


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failures else 0)
