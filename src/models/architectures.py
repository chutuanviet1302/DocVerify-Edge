"""Lightweight PyTorch OCR architectures sized for NVIDIA GTX 1650 (4GB VRAM).

Both modules export cleanly to ONNX (opset 17), ONNX Runtime INT8, and TensorRT FP16/INT8.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """MobileNet-style depthwise separable block to minimize FLOPs and VRAM."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DBNetLite(nn.Module):
    """Lightweight Differentiable Binarization (DBNet) Text Detector.

    Input:  [B, 3, H, W] normalized RGB image (H, W divisible by 16)
    Output: [B, 1, H, W] text probability map in [0, 1]
    """

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.stem = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            DepthwiseSeparableConv(c, c * 2, stride=2),
            DepthwiseSeparableConv(c * 2, c * 2, stride=1),
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableConv(c * 2, c * 4, stride=2),
            DepthwiseSeparableConv(c * 4, c * 4, stride=1),
        )
        self.stage4 = nn.Sequential(
            DepthwiseSeparableConv(c * 4, c * 4, stride=2),
            DepthwiseSeparableConv(c * 4, c * 4, stride=1),
        )

        # Lightweight FPN fusion
        self.lat4 = nn.Conv2d(c * 4, c * 2, kernel_size=1)
        self.lat3 = nn.Conv2d(c * 4, c * 2, kernel_size=1)
        self.lat2 = nn.Conv2d(c * 2, c * 2, kernel_size=1)

        self.head = nn.Sequential(
            nn.Conv2d(c * 2, c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, c // 2, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c // 2, 1, kernel_size=2, stride=2),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.stem(x)  # H/2
        c2 = self.stage2(c1)  # H/4
        c3 = self.stage3(c2)  # H/8
        c4 = self.stage4(c3)  # H/16

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="bilinear", align_corners=False)
        return self.head(p2)


class PARSeqLite(nn.Module):
    """Lightweight CNN + Transformer Sequence Recognizer (PARSeq-inspired) for 32x128 text crops.

    Input:  [B, 3, 32, 128] normalized RGB word/line crop
    Output: [B, 32, vocab_size] character logits
    """

    def __init__(self, vocab_size: int = 97, embed_dim: int = 128, num_heads: int = 4) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16 x 64
            DepthwiseSeparableConv(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 8 x 32
            DepthwiseSeparableConv(64, embed_dim, stride=1),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 4 x 32
            DepthwiseSeparableConv(embed_dim, embed_dim, stride=1),
            nn.AdaptiveAvgPool2d((1, 32)),  # 1 x 32
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.classifier = nn.Linear(embed_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x).squeeze(2).permute(0, 2, 1)  # [B, 32, embed_dim]
        encoded = self.encoder(feat)
        return self.classifier(encoded)
