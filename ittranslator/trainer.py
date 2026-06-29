"""Training loop for the CRNN text recogniser.

Trains on the labelled pictures in ``training_data/`` using CTC loss, holds out
a validation split to report exact-match accuracy, and saves the best
checkpoint (model weights + the charset it was trained on) to ``models/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config
from .dataset import build_torch_dataset, ctc_collate
from .decode import greedy_decode
from .model import build_model


def _split_indices(n: int, val_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_fraction))) if n > 1 else 0
    return perm[n_val:].tolist(), perm[:n_val].tolist()


def evaluate(model, loader, cfg) -> float:
    """Return exact-match (whole-string) accuracy over a loader."""
    import torch

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, _targets, _lengths, texts in loader:
            log_probs = model(images)
            preds = greedy_decode(log_probs, cfg)
            for pred, gold in zip(preds, texts):
                correct += int(pred == gold)
                total += 1
    return correct / total if total else 0.0


def train(
    cfg: Config,
    images_dir: Path,
    labels_csv: Path,
    model_path: Path,
    epochs: int | None = None,
    verbose: bool = True,
) -> dict:
    """Train the recogniser and save the best checkpoint.

    Returns a small summary dict (best accuracy, epochs run, sample count).
    """
    import torch
    from torch.utils.data import DataLoader, Subset

    torch.manual_seed(cfg.seed)
    epochs = epochs if epochs is not None else cfg.epochs

    dataset = build_torch_dataset(cfg, images_dir, labels_csv)
    train_idx, val_idx = _split_indices(len(dataset), cfg.val_fraction, cfg.seed)
    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx) if val_idx else None

    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=ctc_collate
    )
    val_loader = (
        DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, collate_fn=ctc_collate)
        if val_set is not None else None
    )

    model = build_model(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    ctc_loss = torch.nn.CTCLoss(blank=cfg.blank_index, zero_infinity=True)

    best_acc = -1.0
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        n_batches = 0
        for images, targets, target_lengths, _texts in train_loader:
            optimizer.zero_grad()
            log_probs = model(images)                      # (T, B, C)
            t, b, _ = log_probs.shape
            input_lengths = torch.full((b,), t, dtype=torch.long)
            loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.item())
            n_batches += 1

        avg_loss = running / max(1, n_batches)
        if val_loader is not None:
            acc = evaluate(model, val_loader, cfg)
        else:
            acc = evaluate(model, train_loader, cfg)

        if verbose:
            print(f"epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}  val_acc={acc:.3f}")

        if acc >= best_acc:
            best_acc = acc
            torch.save(
                {"state_dict": model.state_dict(), "charset": cfg.charset,
                 "image_height": cfg.image_height, "image_width": cfg.image_width},
                model_path,
            )

    if verbose:
        print(f"Best val accuracy: {best_acc:.3f}  ->  saved {model_path}")
    return {"best_accuracy": best_acc, "epochs": epochs, "num_samples": len(dataset)}
