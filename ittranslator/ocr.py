"""Recognise text in an image.

Two backends are provided:

* :class:`CRNNRecognizer` — the model trained by this project on the pictures in
  ``training_data/``. Best for clear, single-line text similar to the training
  data; this is the backend the task is about.
* :class:`TesseractRecognizer` / :class:`EasyOCRRecognizer` — optional, heavier,
  general-purpose engines used as a fallback for full-page / multi-line photos
  when their libraries happen to be installed.

:func:`load_recognizer` picks the best available backend automatically.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .config import Config, DEFAULT_CONFIG, DEFAULT_MODEL_PATH


class RecognitionResult:
    def __init__(self, text: str, backend: str, confidence: float | None = None):
        self.text = text
        self.backend = backend
        self.confidence = confidence

    def __repr__(self) -> str:
        return f"RecognitionResult(text={self.text!r}, backend={self.backend!r})"


class CRNNRecognizer:
    """Inference with the trained CRNN checkpoint."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, cfg: Config | None = None):
        import torch

        from .model import build_model

        self.cfg = cfg or DEFAULT_CONFIG
        checkpoint = torch.load(model_path, map_location="cpu")
        # Rebuild the exact charset the checkpoint was trained with.
        saved_charset = checkpoint.get("charset")
        if saved_charset and saved_charset != self.cfg.charset:
            self.cfg = Config(charset=saved_charset)
        self.model = build_model(self.cfg)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self._torch = torch

    def recognize(self, image: Image.Image) -> RecognitionResult:
        from .dataset import load_image_array
        from .decode import greedy_decode

        # Reuse the training normalisation for a clean train/inference match.
        arr = load_image_array_from_pil(image, self.cfg)
        tensor = self._torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        with self._torch.no_grad():
            log_probs = self.model(tensor)
        text = greedy_decode(log_probs, self.cfg)[0]
        return RecognitionResult(text=text, backend="crnn")


def load_image_array_from_pil(image: Image.Image, cfg: Config) -> np.ndarray:
    img = image.convert("L").resize((cfg.image_width, cfg.image_height), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return (arr - 0.5) / 0.5


class TesseractRecognizer:
    """General-purpose fallback using the Tesseract engine (pytesseract)."""

    def __init__(self, lang: str = "eng"):
        import pytesseract  # noqa: F401  (import error handled by caller)

        self._pytesseract = pytesseract
        self.lang = lang

    def recognize(self, image: Image.Image) -> RecognitionResult:
        text = self._pytesseract.image_to_string(image, lang=self.lang).strip()
        return RecognitionResult(text=text, backend="tesseract")


class EasyOCRRecognizer:
    """General-purpose fallback using EasyOCR (deep-learning, multi-line)."""

    def __init__(self, languages: tuple[str, ...] = ("en",)):
        import easyocr

        self._reader = easyocr.Reader(list(languages), gpu=False)

    def recognize(self, image: Image.Image) -> RecognitionResult:
        result = self._reader.readtext(np.array(image), detail=0, paragraph=True)
        text = "\n".join(result).strip()
        return RecognitionResult(text=text, backend="easyocr")


def load_recognizer(
    model_path: Path = DEFAULT_MODEL_PATH,
    cfg: Config | None = None,
    prefer: str = "auto",
):
    """Return the best available recogniser.

    ``prefer`` may be ``"crnn"``, ``"tesseract"``, ``"easyocr"`` or ``"auto"``.
    In ``auto`` mode the trained CRNN checkpoint is used when present, otherwise
    we fall back to whichever general engine is installed.
    """
    errors: list[str] = []

    def try_crnn():
        if not Path(model_path).exists():
            errors.append(f"no trained model at {model_path} (run train.py)")
            return None
        try:
            return CRNNRecognizer(model_path=model_path, cfg=cfg)
        except Exception as exc:                      # pragma: no cover - defensive
            errors.append(f"crnn unavailable: {exc}")
            return None

    def try_tesseract():
        try:
            return TesseractRecognizer()
        except Exception as exc:
            errors.append(f"tesseract unavailable: {exc}")
            return None

    def try_easyocr():
        try:
            return EasyOCRRecognizer()
        except Exception as exc:
            errors.append(f"easyocr unavailable: {exc}")
            return None

    order = {
        "crnn": [try_crnn],
        "tesseract": [try_tesseract],
        "easyocr": [try_easyocr],
        "auto": [try_crnn, try_tesseract, try_easyocr],
    }.get(prefer)
    if order is None:
        raise ValueError(f"unknown recogniser preference: {prefer!r}")

    for factory in order:
        recognizer = factory()
        if recognizer is not None:
            return recognizer

    raise RuntimeError(
        "No text recogniser available. Tried:\n  - " + "\n  - ".join(errors)
        + "\nTrain the model with `python train.py` or install pytesseract/easyocr."
    )
