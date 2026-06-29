#!/usr/bin/env python3
"""Populate ``training_data/`` with labelled, real-life-style text pictures.

Usage:
    python generate_training_data.py --count 400

This renders words/phrases onto noisy photographic backgrounds (gradients,
blur, rotation, sensor noise) and writes ``training_data/labels.csv``. Run it
before training so the recogniser has data to learn from.
"""

from __future__ import annotations

import argparse

from ittranslator.config import (
    DEFAULT_CONFIG,
    TRAINING_IMAGES_DIR,
    TRAINING_LABELS_CSV,
)
from ittranslator.synth import generate_dataset


def main() -> None:
    cfg = DEFAULT_CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=300, help="number of images to create")
    parser.add_argument("--seed", type=int, default=cfg.seed, help="random seed")
    parser.add_argument("--width", type=int, default=cfg.image_width)
    parser.add_argument("--height", type=int, default=cfg.image_height)
    args = parser.parse_args()

    n = generate_dataset(
        out_dir=TRAINING_IMAGES_DIR,
        labels_csv=TRAINING_LABELS_CSV,
        count=args.count,
        width=args.width,
        height=args.height,
        seed=args.seed,
    )
    print(f"Wrote {n} images to {TRAINING_IMAGES_DIR}")
    print(f"Labels: {TRAINING_LABELS_CSV}")


if __name__ == "__main__":
    main()
