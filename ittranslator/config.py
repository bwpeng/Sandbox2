"""Project-wide configuration.

Everything that the data generator, the model, the trainer and the inference
code need to agree on lives here so the pieces stay in sync.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from pathlib import Path

# Repository layout ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DATA_DIR = PROJECT_ROOT / "training_data"
TRAINING_IMAGES_DIR = TRAINING_DATA_DIR / "images"
TRAINING_LABELS_CSV = TRAINING_DATA_DIR / "labels.csv"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "crnn.pt"


def build_charset() -> str:
    """Characters the recogniser is able to output.

    Index 0 is reserved by the CTC loss for the "blank" symbol, so the usable
    alphabet starts at index 1. Keep this stable: a trained checkpoint is only
    compatible with the charset it was trained on.
    """
    letters = string.ascii_letters          # a-z A-Z
    digits = string.digits                  # 0-9
    punctuation = " .,!?:;'\"-/()&@#%+="     # common real-world punctuation
    return letters + digits + punctuation


@dataclass
class Config:
    """Hyper-parameters and shared constants.

    Defaults are deliberately modest so the model trains on CPU in minutes on
    the sample data shipped in ``training_data/``.
    """

    # Image geometry fed to the network.
    image_height: int = 32
    image_width: int = 160          # images are resized/padded to this width
    channels: int = 1               # grayscale

    # Recognised alphabet. ``blank`` (CTC) is implicitly index 0.
    charset: str = field(default_factory=build_charset)

    # Model capacity.
    cnn_out_channels: int = 256
    rnn_hidden: int = 256
    rnn_layers: int = 2
    dropout: float = 0.1

    # Training.
    batch_size: int = 16
    epochs: int = 40
    learning_rate: float = 1e-3
    val_fraction: float = 0.15
    seed: int = 1234

    # Default target language for translation (ISO-639-1).
    target_language: str = "es"     # Spanish — my chosen language of choice

    @property
    def num_classes(self) -> int:
        """Alphabet size + 1 for the CTC blank symbol."""
        return len(self.charset) + 1

    @property
    def blank_index(self) -> int:
        return 0

    def char_to_index(self) -> dict[str, int]:
        # +1 because index 0 is the CTC blank.
        return {ch: i + 1 for i, ch in enumerate(self.charset)}

    def index_to_char(self) -> dict[int, str]:
        return {i + 1: ch for i, ch in enumerate(self.charset)}

    def encode(self, text: str) -> list[int]:
        """Map a string to a list of class indices, dropping unknown chars."""
        table = self.char_to_index()
        return [table[ch] for ch in text if ch in table]


DEFAULT_CONFIG = Config()
