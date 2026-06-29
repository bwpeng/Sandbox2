"""The trainable text recogniser: a CRNN (CNN + BiLSTM) with a CTC head.

This is the standard architecture for reading a line of text from an image
without needing per-character bounding boxes:

    image -> convolutional feature extractor -> sequence of feature columns
          -> bidirectional LSTM (reads the columns left-to-right and back)
          -> per-column class scores -> CTC loss / greedy decoding

The CNN learns the visual *patterns* of glyphs from the training pictures; the
LSTM models how characters follow one another; CTC aligns the variable-length
prediction to the variable-length label without explicit segmentation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import Config


class CRNN(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

        def conv_block(in_c: int, out_c: int, pool: tuple[int, int] | None) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            ]
            if pool is not None:
                layers.append(nn.MaxPool2d(kernel_size=pool, stride=pool))
            return nn.Sequential(*layers)

        # Downsample height to 1 while keeping enough width as the time axis.
        # With image_height=32 the four height-pooling steps (2,2,2,2) -> 2,
        # then a final (2,1) pool -> 1. Width is pooled less aggressively so the
        # output sequence stays long enough for the CTC alignment.
        c = cfg.channels
        self.cnn = nn.Sequential(
            conv_block(c, 64, pool=(2, 2)),          # H/2,  W/2
            conv_block(64, 128, pool=(2, 2)),        # H/4,  W/4
            conv_block(128, 256, pool=(2, 1)),       # H/8,  W/4
            conv_block(256, cfg.cnn_out_channels, pool=(2, 1)),  # H/16, W/4
            conv_block(cfg.cnn_out_channels, cfg.cnn_out_channels, pool=(2, 1)),  # H/32
        )

        self.rnn = nn.LSTM(
            input_size=cfg.cnn_out_channels,
            hidden_size=cfg.rnn_hidden,
            num_layers=cfg.rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=cfg.dropout if cfg.rnn_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(cfg.rnn_hidden * 2, cfg.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: (B, C, H, W) -> log-probabilities (T, B, num_classes).

        The (T, B, C) layout is what ``nn.CTCLoss`` expects.
        """
        feats = self.cnn(x)                  # (B, C', H', W')
        b, ch, h, w = feats.shape
        if h != 1:
            # Collapse any residual height into the channel/width via mean so the
            # model is robust to small geometry changes.
            feats = feats.mean(dim=2, keepdim=True)
            h = 1
        feats = feats.squeeze(2)             # (B, C', W')
        feats = feats.permute(0, 2, 1)       # (B, W', C')  -> sequence of columns
        seq, _ = self.rnn(feats)             # (B, W', 2*hidden)
        logits = self.classifier(seq)        # (B, W', num_classes)
        log_probs = logits.log_softmax(dim=2)
        return log_probs.permute(1, 0, 2)    # (T=W', B, num_classes)


def build_model(cfg: Config) -> CRNN:
    return CRNN(cfg)
