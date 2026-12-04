"""
Research-aligned visual branch: 3D facial landmarks -> pseudo-images -> CNN-LSTM.

Reference: Jallaglag et al. (BioMedInformatics, 2026), which samples 16
frames and models spatial structure with a lightweight CNN and temporal
dynamics with an LSTM. This module is an experimental component and is not
yet wired into the main multimodal training pipeline.

Input contract:
  landmarks: float tensor/array shaped (B, T, N, 3), xyz coordinates.
Output:
  logits: (B, 2)
  frame_features: (B, T, 128), useful for diagnostics.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def landmarks_to_pseudoimages(landmarks, image_size=224):
    """Rasterize normalized xyz landmark coordinates to (T,3,H,W).

    Each channel represents normalized x, y, or z values at landmark locations.
    This intentionally simple representation is a reproducible baseline, not
    a pixel-accurate recreation of the paper's undisclosed implementation.
    """
    x = np.asarray(landmarks, dtype=np.float32)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("Expected landmarks with shape (T, N, 3).")
    out = np.zeros((x.shape[0], 3, image_size, image_size), dtype=np.float32)
    for t, frame in enumerate(x):
        finite = np.isfinite(frame).all(axis=1)
        pts = frame[finite]
        if not len(pts):
            continue
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        pts = (pts - lo) / np.maximum(hi - lo, 1e-6)
        coords = np.clip(np.rint(pts[:, :2] * (image_size - 1)).astype(int), 0, image_size - 1)
        vals = np.clip(pts[:, 2], 0, 1)
        for i, (px, py) in enumerate(coords):
            out[t, 0, py, px] = max(out[t, 0, py, px], pts[i, 0])
            out[t, 1, py, px] = max(out[t, 1, py, px], pts[i, 1])
            out[t, 2, py, px] = max(out[t, 2, py, px], vals[i])
    return out


def uniform_sample(sequence, frames=16):
    """Uniformly sample a (T,N,3) sequence; repeat if shorter than frames."""
    x = np.asarray(sequence)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("Expected sequence shape (T, N, 3).")
    if len(x) == 0:
        raise ValueError("Cannot sample an empty landmark sequence.")
    idx = np.linspace(0, len(x) - 1, frames).round().astype(int)
    return x[idx]


class LandmarkCNNLSTM(nn.Module):
    """Small CNN frame encoder + 2-layer LSTM temporal classifier."""
    def __init__(self, hidden=64, dropout=0.5):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(64, 128), nn.ReLU(), nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(128, hidden, num_layers=2, batch_first=True,
                            dropout=dropout)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, frames):
        """frames: (B,T,3,H,W), typically T=16 and H=W=224."""
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("Expected frames with shape (B,T,3,H,W).")
        b, t, c, h, w = frames.shape
        feat = self.cnn(frames.reshape(b * t, c, h, w)).reshape(b, t, 128)
        seq, _ = self.lstm(feat)
        return self.classifier(seq[:, -1]), feat


class PaperACNNLSTM(nn.Module):
    """Config-driven Paper A CNN-LSTM matching ``configs/paper_a_daic.yaml``.

    Uses 3 conv blocks (channels ``[32, 64, 128]``) with max-pooling after
    configured layers, ``AdaptiveAvgPool2d((1, 1))``, a single-layer LSTM, and a
    single-logit linear head for ``BCEWithLogitsLoss``.
    """

    def __init__(
        self,
        conv_channels: tuple[int, ...] = (32, 64, 128),
        pool_after_conv: tuple[int, ...] = (0, 1),
        lstm_hidden: int = 128,
        lstm_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 3
        pool_set = set(pool_after_conv)
        for idx, out_ch in enumerate(conv_channels):
            layers.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(),
                ]
            )
            if idx in pool_set:
                layers.append(nn.MaxPool2d(2))
            in_ch = out_ch
        layers.extend([nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()])
        self.cnn = nn.Sequential(*layers)

        self.lstm = nn.LSTM(
            input_size=in_ch,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        feat_dim = lstm_hidden * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, 1))

    def forward(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """frames: ``(B, T, 3, H, W)`` -> ``(logits (B, 1), frame_features (B, T, C))``."""
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("Expected frames with shape (B,T,3,H,W).")
        b, t, c, h, w = frames.shape
        feat = self.cnn(frames.reshape(b * t, c, h, w)).reshape(b, t, -1)
        seq, _ = self.lstm(feat)
        return self.classifier(seq[:, -1]), feat
