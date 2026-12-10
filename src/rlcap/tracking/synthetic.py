"""A synthetic tracker: a parametric hand that reaches, pinches, carries and releases. For tests, demos and dry runs
of the whole pipeline without a camera or an API key."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from rlcap.hand import model as H
from rlcap.tracking.base import HandTracker, register
from rlcap.tracking.schema import HandTrack


def pick_place_motion(T: int = 150, side: str = "right", seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(T, 21, 3) world keypoints (z up, metres) and (T,) pinch closure in [0, 1]."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, T)
    start = np.array([0.35, -0.15 if side == "right" else 0.15, 0.25])
    obj = np.array([0.45, 0.0, 0.05]) + rng.normal(0, 0.01, 3)
    goal = np.array([0.40, 0.20 if side == "right" else -0.20, 0.05])
    # phases: reach (0-.3) close (.3-.4) carry (.4-.7) open (.7-.8) retreat
    pos = np.zeros((T, 3))
    for i, u in enumerate(s):
        if u < 0.3:
            a = _ease(u / 0.3)
            pos[i] = start + a * (obj + [0, 0, 0.02] - start)
        elif u < 0.4:
            pos[i] = obj + [0, 0, 0.02]
        elif u < 0.7:
            a = _ease((u - 0.4) / 0.3)
            lift = 0.12 * np.sin(np.pi * a)
            pos[i] = obj + a * (goal - obj) + [0, 0, 0.02 + lift]
        elif u < 0.8:
            pos[i] = goal + [0, 0, 0.02]
        else:
            a = _ease((u - 0.8) / 0.2)
            pos[i] = goal + [0, 0, 0.02 + 0.15 * a]
    closure = np.interp(s, [0, 0.3, 0.4, 0.7, 0.8, 1.0], [0, 0, 1, 1, 0, 0])
    kp = np.zeros((T, 21, 3))
    # palm faces down (back of the hand up), fingers forward (+x world)
    R0 = Rot.from_euler("z", -90, degrees=True)
    for i in range(T):
        curl = np.zeros((5, 3))
        c = closure[i]
        curl[0] = [0.2 + 0.5 * c, 0.15 + 0.35 * c, 0.1 + 0.3 * c]        # thumb opposes
        curl[1] = [0.35 + 0.45 * c, 0.35 + 0.5 * c, 0.2 + 0.35 * c]    # index pinches
        curl[2:] = [[1.0, 1.2, 0.8]] * 3                                # other fingers tucked
        Tp = np.eye(4)
        Tp[:3, :3] = (Rot.from_euler("z", 10 * np.sin(2 * np.pi * s[i]), degrees=True) * R0).as_matrix()
        Tp[:3, 3] = pos[i] - Tp[:3, :3] @ np.array([0, 0.11, -0.03])   # pinch point ~ at pos
        kp[i] = H.hand_fk(curl, 0.0, Tp, side=side)
    return kp, closure


def _ease(a):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(a, 0, 1))


@register("synthetic")
class SyntheticTracker(HandTracker):
    """Ignores the video's pixels (only its length / fps are used when given)."""

    def __init__(self, frames: int = 150, fps: float = 30.0, hands: list[str] | None = None, noise_m: float = 0.0,
                 seed: int = 0, **cfg):
        super().__init__(**cfg)
        self.frames, self.fps, self.hands = frames, fps, hands or ["right"]
        self.noise_m, self.seed = noise_m, seed

    def track(self, video: str | Path | np.ndarray | None = None, fps: float | None = None) -> HandTrack:
        T = len(video) if isinstance(video, np.ndarray) else self.frames
        rng = np.random.default_rng(self.seed)
        kps = []
        for k, side in enumerate(self.hands):
            kp, _ = pick_place_motion(T, side, self.seed + k)
            kps.append(kp + rng.normal(0, self.noise_m, kp.shape))
        kp = np.stack(kps, 1)
        return HandTrack(kp, np.ones(kp.shape[:3]), fps or self.fps, list(self.hands), "world", "synthetic")
