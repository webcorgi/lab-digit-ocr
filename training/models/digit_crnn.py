"""Ultra-lightweight Handwritten Numeric Sequence Recognizer (DigitCRNN).

Architecture:
    Input: (B, 1, 32, 128) normalized grayscale image in [-1, 1]
    CNN Backbone: Compact Depthwise-Separable + Residual blocks -> (B, 192, 1, 32)
    Sequence Head: 2-layer BiGRU (hidden=128) -> (B, 32, 256)
    Classifier: Linear(256 -> 14) strictly restricted to [blank, 0-9, ., ,, -]

Size:
    ~0.75M parameters -> ~3.0 MB FP32 ONNX (~0.9 MB INT8 quantized ONNX).
    Runs in ~4-8 ms per cell on a single Cloud Run CPU vCPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from charset import NUM_CTC_CLASSES


class ConvBNReLU(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int | tuple[int, int] = 1,
    ) -> None:
        super().__init__()
        self.use_residual = (in_ch == out_ch) and (stride == 1 or stride == (1, 1))
        self.dw = ConvBNReLU(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch)
        self.pw = ConvBNReLU(in_ch, out_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw(self.dw(x))
        if self.use_residual:
            return out + x
        return out


class DigitCRNN(nn.Module):
    """Compact CRNN for variable-length handwritten numbers (`0123456789.,-`)."""

    def __init__(
        self,
        num_classes: int = NUM_CTC_CLASSES,
        rnn_hidden: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        # Input: (B, 1, 32, 128)
        self.features = nn.Sequential(
            # -> (B, 32, 16, 64)
            ConvBNReLU(1, 32, kernel_size=3, stride=2, padding=1),
            DepthwiseSeparableBlock(32, 64, stride=1),
            # -> (B, 64, 8, 32)
            DepthwiseSeparableBlock(64, 64, stride=2),
            DepthwiseSeparableBlock(64, 128, stride=1),
            DepthwiseSeparableBlock(128, 128, stride=1),
            # Reduce height only, keep W=32 time steps -> (B, 128, 4, 32)
            DepthwiseSeparableBlock(128, 160, stride=(2, 1)),
            DepthwiseSeparableBlock(160, 160, stride=1),
            # -> (B, 192, 2, 32)
            DepthwiseSeparableBlock(160, 192, stride=(2, 1)),
            # Collapse height 2 -> 1 while preserving W=32 -> (B, 192, 1, 32)
            ConvBNReLU(192, 192, kernel_size=(2, 1), stride=(1, 1), padding=(0, 0)),
        )

        self.rnn = nn.GRU(
            input_size=192,
            hidden_size=rnn_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (B, T=32, num_classes=14)."""
        feat = self.features(x)  # (B, 192, 1, 32)
        feat = feat.squeeze(2).permute(0, 2, 1)  # (B, 32, 192)
        seq, _ = self.rnn(feat)  # (B, 32, 256)
        logits = self.classifier(self.head_dropout(seq))  # (B, 32, 14)
        return logits


if __name__ == "__main__":
    model = DigitCRNN()
    dummy = torch.randn(1, 1, 32, 128)
    out = model(dummy)
    params = sum(p.numel() for p in model.parameters())
    print(f"DigitCRNN output shape: {tuple(out.shape)}, params: {params:,}")
