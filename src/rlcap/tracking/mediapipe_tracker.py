"""MediaPipe Hands: local, offline, CPU-fast. The free fallback and the reference the cloud trackers are checked
against. Returns 2D pixels lifted to metric camera-frame 3D with the hand-size prior (tracking/lift.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rlcap.io_video import default_K, read_video
from rlcap.tracking.base import HandTracker, register
from rlcap.tracking.lift import lift_to_camera
from rlcap.tracking.schema import HandTrack, interpolate_gaps


@register("mediapipe")
class MediaPipeTracker(HandTracker):
    def __init__(self, hands: list[str] | None = None, stride: int = 1, max_frames: int | None = None,
                 min_detection_confidence: float = 0.5, model_complexity: int = 1, hfov_deg: float = 65.0,
                 K: list | None = None, hand_scale: float = 1.0, max_gap: int = 10, mirrored: bool = False, **cfg):
        super().__init__(**cfg)
        self.hands = hands or ["left", "right"]
        self.stride, self.max_frames = stride, max_frames
        self.min_det, self.complexity = min_detection_confidence, model_complexity
        self.hfov, self.K, self.hand_scale, self.max_gap = hfov_deg, K, hand_scale, max_gap
        self.mirrored = mirrored

    def track(self, video: str | Path | np.ndarray, fps: float | None = None) -> HandTrack:
        import mediapipe as mp

        if isinstance(video, np.ndarray):
            frames, vfps = video[:: self.stride], (fps or 30.0)
        else:
            frames, vfps = read_video(video, self.stride, self.max_frames)
            vfps = fps or vfps
        fps_out = vfps / self.stride
        T, h, w = frames.shape[:3]
        K = np.asarray(self.K, float) if self.K is not None else default_K(w, h, self.hfov)
        uv = np.full((T, len(self.hands), 21, 2), np.nan)
        rz = np.full((T, len(self.hands), 21), np.nan)
        conf = np.zeros((T, len(self.hands), 21))
        with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                      model_complexity=self.complexity,
                                      min_detection_confidence=self.min_det) as det:
            for t, f in enumerate(frames):
                res = det.process(np.ascontiguousarray(f))
                if not res.multi_hand_landmarks:
                    continue
                for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    # MediaPipe labels assume a mirrored (selfie) image; swap them for a world-facing camera
                    side = hd.classification[0].label.lower()
                    if not self.mirrored:
                        side = {"left": "right", "right": "left"}[side]
                    if side not in self.hands:
                        continue
                    k = self.hands.index(side)
                    a = np.array([[p.x * w, p.y * h, p.z * w] for p in lm.landmark])
                    uv[t, k], rz[t, k] = a[:, :2], a[:, 2]
                    conf[t, k] = hd.classification[0].score
        kp = np.full((T, len(self.hands), 21, 3), np.nan)
        for k in range(len(self.hands)):
            kp[:, k] = interpolate_gaps(lift_to_camera(uv[:, k], K, rz[:, k], self.hand_scale), self.max_gap)
        return HandTrack(kp, conf, fps_out, list(self.hands), "camera", "mediapipe", K, (w, h))
