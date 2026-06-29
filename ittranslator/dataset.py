"""Load the labelled pictures in ``training_data/`` for the PyTorch trainer.

The dataset reads ``training_data/labels.csv`` (``filename,text``) and yields
``(image_tensor, encoded_target, target_length, raw_text)`` tuples. Images are
converted to grayscale and resized to the network's fixed input geometry.

``torch`` is imported lazily so this module can be inspected without it.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from .config import Config


def read_labels(labels_csv: Path) -> list[tuple[str, str]]:
    """Return ``[(filename, text), ...]`` from a labels CSV."""
    rows: list[tuple[str, str]] = []
    with open(labels_csv, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "filename" not in reader.fieldnames:
            raise ValueError(
                f"{labels_csv} must have a header row with 'filename,text' columns"
            )
        for row in reader:
            filename = (row.get("filename") or "").strip()
            text = (row.get("text") or "").strip()
            if filename:
                rows.append((filename, text))
    return rows


def load_image_array(path: Path, cfg: Config) -> np.ndarray:
    """Load an image as a normalised ``float32`` array of shape (H, W).

    Pixels are scaled to roughly ``[-1, 1]`` which keeps training stable.
    """
    img = Image.open(path).convert("L").resize(
        (cfg.image_width, cfg.image_height), Image.BILINEAR
    )
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return (arr - 0.5) / 0.5


def build_torch_dataset(cfg: Config, images_dir: Path, labels_csv: Path):
    """Construct a ``torch.utils.data.Dataset`` for the labelled images.

    Defined as a closure so importing this module never requires torch.
    """
    import torch
    from torch.utils.data import Dataset

    pairs = read_labels(labels_csv)
    # Drop labels containing characters outside the configured charset so the
    # CTC target is always representable.
    table = cfg.char_to_index()
    usable = [
        (fn, txt) for fn, txt in pairs
        if txt and all(ch in table for ch in txt)
    ]
    if not usable:
        raise ValueError(
            f"No usable labelled samples found in {labels_csv}. "
            "Run generate_training_data.py first."
        )

    class TextImageDataset(Dataset):
        def __init__(self) -> None:
            self.samples = usable

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int):
            filename, text = self.samples[idx]
            arr = load_image_array(images_dir / filename, cfg)
            image = torch.from_numpy(arr).unsqueeze(0)        # (1, H, W)
            target = torch.tensor(cfg.encode(text), dtype=torch.long)
            return image, target, torch.tensor(len(target), dtype=torch.long), text

    return TextImageDataset()


def ctc_collate(batch):
    """Collate variable-length CTC targets into flat tensors for the loss."""
    import torch

    images, targets, lengths, texts = zip(*batch)
    images = torch.stack(images, dim=0)
    targets = torch.cat(targets, dim=0) if any(len(t) for t in targets) else torch.tensor([], dtype=torch.long)
    lengths = torch.stack(lengths, dim=0)
    return images, targets, lengths, list(texts)
