#!/usr/bin/env python3
"""Read the text in a picture and translate it.

This is the main entry point. It:
  1. loads an image,
  2. recognises the text with the trained CRNN model (or an installed fallback
     OCR engine),
  3. translates the recognised text into the target language.

Examples:
    python translate_image.py examples/photo.png
    python translate_image.py photo.jpg --target fr
    python translate_image.py photo.jpg --target de --ocr crnn --translator deep
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

from ittranslator.config import DEFAULT_CONFIG, DEFAULT_MODEL_PATH
from ittranslator.ocr import load_recognizer
from ittranslator.translator import translate


def run(image_path: Path, target: str, ocr_pref: str, tr_pref: str,
        source: str, model_path: Path):
    image = Image.open(image_path)

    recognizer = load_recognizer(model_path=model_path, prefer=ocr_pref)
    recognition = recognizer.recognize(image)

    translation = translate(
        recognition.text, target_language=target,
        source_language=source, prefer=tr_pref,
    )
    return recognition, translation


def main() -> int:
    cfg = DEFAULT_CONFIG
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", help="path to the input picture")
    parser.add_argument("--target", "-t", default=cfg.target_language,
                        help=f"target language (ISO-639-1, default {cfg.target_language})")
    parser.add_argument("--source", "-s", default="auto", help="source language (default auto)")
    parser.add_argument("--ocr", default="auto",
                        choices=["auto", "crnn", "tesseract", "easyocr"],
                        help="text-recognition backend")
    parser.add_argument("--translator", default="auto",
                        choices=["auto", "deep", "argos", "offline"],
                        help="translation backend")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Image not found: {image_path}", file=sys.stderr)
        return 1

    try:
        recognition, translation = run(
            image_path, args.target, args.ocr, args.translator,
            args.source, Path(args.model_path),
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"Image:              {image_path}")
    print(f"Recognised text:    {recognition.text!r}  (via {recognition.backend})")
    print(f"Translated ({args.target}):    {translation.translated_text!r}  "
          f"(via {translation.backend})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
