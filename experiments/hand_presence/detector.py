"""HandPresence: load the checkpoint once, then ask "is there a hand?" for RGB frames (numpy HxWx3 uint8).

    from detector import HandPresence
    det = HandPresence("checkpoints/mnv4s_hand_v2.pt")   # cuda if available, else cpu
    p = det.predict([frame])                             # -> array of p(hand), one per frame
    det.is_hand(frame)                                   # -> (bool, p)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import timm
import torch

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEFAULT_CKPT = Path(__file__).resolve().parent / "checkpoints" / "mnv4s_hand_v2.pt"


class HandPresence:
    def __init__(self, ckpt: str | Path = DEFAULT_CKPT, device: str | None = None, threshold: float = 0.5):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location="cpu")
        self.model = timm.create_model(ck["model"], pretrained=False, num_classes=1)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.size, self.threshold = ck["size"], threshold

    def preprocess(self, frames) -> torch.Tensor:
        # Whole frame squashed to a square (no center crop), exactly as in training.
        x = np.stack([cv2.resize(f[..., :3], (self.size, self.size), interpolation=cv2.INTER_AREA) for f in frames])
        x = (x.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> np.ndarray:
        x = x.to(self.device, non_blocking=True)
        if self.device == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = self.model(x)
        else:
            logit = self.model(x)
        return torch.sigmoid(logit.float().squeeze(1)).cpu().numpy()

    def predict(self, frames, batch: int = 64) -> np.ndarray:
        return np.concatenate([self.forward(self.preprocess(frames[i:i + batch]))
                               for i in range(0, len(frames), batch)])

    def is_hand(self, frame) -> tuple[bool, float]:
        p = float(self.predict([frame])[0])
        return p >= self.threshold, p


def median_smooth(p: np.ndarray, k: int) -> np.ndarray:
    k = max(1, k | 1)
    pad = np.pad(p, k // 2, mode="edge")
    return np.array([np.median(pad[i:i + k]) for i in range(len(p))])
