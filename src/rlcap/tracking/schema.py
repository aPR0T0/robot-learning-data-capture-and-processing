"""HandTrack: what every tracker returns, whatever model produced it."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class HandTrack:
    """Per-frame 21-keypoint hands.

    keypoints   (T, H, 21, 3) float; NaN where a hand is not seen
    confidence  (T, H, 21) in [0, 1]
    hands       H side names, e.g. ["right"] or ["left", "right"]
    frame       "camera" (metres, OpenCV camera: x right, y down, z forward), "world" (metres, z up) or
                "image" (pixels in x, y; z relative and unitless)
    K           3x3 intrinsics when known (needed to lift "image" tracks to "camera")
    """

    keypoints: np.ndarray
    confidence: np.ndarray
    fps: float
    hands: list[str]
    frame: str = "camera"
    source: str = ""
    K: np.ndarray | None = None
    image_size: tuple[int, int] | None = None   # (width, height)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.keypoints = np.asarray(self.keypoints, float)
        self.confidence = np.asarray(self.confidence, float)
        if self.keypoints.ndim != 4 or self.keypoints.shape[2:] != (21, 3):
            raise ValueError(f"keypoints must be (T, H, 21, 3), got {self.keypoints.shape}")
        if self.keypoints.shape[1] != len(self.hands):
            raise ValueError(f"{self.keypoints.shape[1]} hands in keypoints but hands={self.hands}")

    @property
    def T(self) -> int:
        return self.keypoints.shape[0]

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.T) / float(self.fps)

    def hand(self, side: str) -> np.ndarray:
        return self.keypoints[:, self.hands.index(side)]

    def visible(self, side: str, min_conf: float = 0.3) -> np.ndarray:
        h = self.hands.index(side)
        return np.isfinite(self.keypoints[:, h]).all((-1, -2)) & (self.confidence[:, h].mean(-1) >= min_conf)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"fps": self.fps, "hands": self.hands, "frame": self.frame, "source": self.source,
                "image_size": self.image_size, "meta": self.meta}
        arrays = {"keypoints": self.keypoints, "confidence": self.confidence, "meta": np.array(json.dumps(meta))}
        if self.K is not None:
            arrays["K"] = np.asarray(self.K, float)
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> HandTrack:
        z = np.load(path, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        return cls(z["keypoints"], z["confidence"], m["fps"], m["hands"], m["frame"], m["source"],
                   z["K"] if "K" in z else None, tuple(m["image_size"]) if m.get("image_size") else None,
                   m.get("meta", {}))


def interpolate_gaps(kp: np.ndarray, max_gap: int = 10) -> np.ndarray:
    """Linearly fill NaN runs of at most ``max_gap`` frames along axis 0 (each coordinate independently)."""
    kp = np.array(kp, float)
    flat = kp.reshape(len(kp), -1)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col)
        if ok.all() or not ok.any():
            continue
        idx = np.arange(len(col))
        filled = np.interp(idx, idx[ok], col[ok])
        # only fill short interior gaps
        bad = ~ok
        start = None
        for i in range(len(col) + 1):
            b = i < len(col) and bad[i]
            if b and start is None:
                start = i
            elif not b and start is not None:
                if start > 0 and i < len(col) and i - start <= max_gap:
                    col[start:i] = filled[start:i]
                start = None
    return flat.reshape(kp.shape)
