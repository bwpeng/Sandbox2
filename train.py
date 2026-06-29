#!/usr/bin/env python3
"""Train the CRNN text recogniser on the pictures in ``training_data/``.

Usage:
    python train.py --epochs 40

The best checkpoint (by validation accuracy) is written to ``models/crnn.pt``.
If ``training_data/`` is empty, run ``generate_training_data.py`` first.
"""

from __future__ import annotations

import argparse
import sys

from ittranslator.config import (
    DEFAULT_CONFIG,
    DEFAULT_MODEL_PATH,
    TRAINING_IMAGES_DIR,
    TRAINING_LABELS_CSV,
)
from ittranslator.trainer import train


def main() -> int:
    cfg = DEFAULT_CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.learning_rate)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--images-dir", default=str(TRAINING_IMAGES_DIR))
    parser.add_argument("--labels-csv", default=str(TRAINING_LABELS_CSV))
    args = parser.parse_args()

    if not TRAINING_LABELS_CSV.exists():
        print(
            f"No labels found at {TRAINING_LABELS_CSV}.\n"
            "Generate training data first:  python generate_training_data.py",
            file=sys.stderr,
        )
        return 1

    from dataclasses import replace
    run_cfg = replace(cfg, batch_size=args.batch_size, learning_rate=args.lr)

    from pathlib import Path
    summary = train(
        cfg=run_cfg,
        images_dir=Path(args.images_dir),
        labels_csv=Path(args.labels_csv),
        model_path=Path(args.model_path),
        epochs=args.epochs,
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
