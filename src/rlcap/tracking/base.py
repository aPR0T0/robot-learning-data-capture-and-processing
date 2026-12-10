"""Tracker interface and registry. A tracker turns a video (a path or a (T, H, W, 3) uint8 array) into a HandTrack.

    tracker = make_tracker("cartwheel")                      # configs/tracking/cartwheel.yaml
    tracker = make_tracker("nanobanana", model="gemini-3-pro-image-preview", stride=2)
    track = tracker.track("hand.mp4")
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from rlcap import config as C
from rlcap.tracking.schema import HandTrack

_TRACKERS: dict[str, type[HandTracker]] = {}


def register(name: str):
    def deco(cls):
        _TRACKERS[name] = cls
        cls.name = name
        return cls
    return deco


class HandTracker(ABC):
    name = "base"

    def __init__(self, **cfg: Any):
        self.cfg = cfg

    @abstractmethod
    def track(self, video: str | Path | np.ndarray, fps: float | None = None) -> HandTrack: ...


def available() -> list[str]:
    _import_all()
    return sorted(_TRACKERS)


def make_tracker(name_or_cfg: str | dict, overrides: list[str] | dict | None = None, **kw) -> HandTracker:
    """Build a tracker from a config name (``configs/tracking/<name>.yaml``), a dict, or a registered type name."""
    _import_all()
    if isinstance(name_or_cfg, dict):
        cfg = C.load(name_or_cfg, overrides=overrides)
    else:
        try:
            cfg = C.load(name_or_cfg, "tracking", overrides)
        except FileNotFoundError:
            if name_or_cfg not in _TRACKERS:
                raise
            cfg = C.apply_overrides({"type": name_or_cfg}, overrides or {})
    cfg = {**cfg, **kw}                  # keyword arguments replace whole values (and are not copied)
    typ = cfg.pop("type")
    if typ not in _TRACKERS:
        raise KeyError(f"unknown tracker type {typ!r}; registered: {sorted(_TRACKERS)}")
    return _TRACKERS[typ](**cfg)


def _import_all():
    from rlcap.tracking import cartwheel, mediapipe_tracker, nanobanana, synthetic  # noqa: F401
