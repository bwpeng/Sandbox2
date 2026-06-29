"""ittranslator: recognise text in real-life pictures and translate it.

The package is split into small, independently usable pieces:

- :mod:`ittranslator.config`     project-wide constants (charset, paths, sizes)
- :mod:`ittranslator.dataset`    load the labelled pictures in ``training_data/``
- :mod:`ittranslator.model`      the trainable CRNN text recogniser (PyTorch)
- :mod:`ittranslator.trainer`    the training loop
- :mod:`ittranslator.decode`     turn raw model output into strings (CTC greedy)
- :mod:`ittranslator.ocr`        run recognition on an image (trained model or
                                 an optional Tesseract / EasyOCR fallback)
- :mod:`ittranslator.translator` translate the recognised text

Heavy dependencies (torch, deep-translator, ...) are imported lazily inside the
modules that need them, so importing this package is always cheap and never
fails just because an optional backend is missing.
"""

from .config import Config, DEFAULT_CONFIG

__all__ = ["Config", "DEFAULT_CONFIG", "__version__"]

__version__ = "0.1.0"
