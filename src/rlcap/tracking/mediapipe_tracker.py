"""MediaPipe Hands: local, offline, CPU-fast. The free fallback and the reference the cloud trackers are checked
against. Returns 2D pixels lifted to metric camera-frame 3D with the hand-size prior (tracking/lift.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rlcap.io_video import default_K, read_video
from rlcap.tracking.base import HandTracker, register
from rlcap.tracking.lift import lift_to_camera
from rlcap.tracking.schema import HandTrack, interpolate_gaps


MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/"
             "hand_landmarker.task")


def hand_landmarker_model(path: str | None = None) -> Path:
    """The Tasks API model file: ``path``, else ``$RLCAP_MEDIAPIPE_MODEL``, else downloaded once from Google's
    model bucket into ``~/.cache/rlcap``."""
    import os
    import urllib.request

    path = path or os.environ.get("RLCAP_MEDIAPIPE_MODEL")
    if path:
        return Path(path)
    dst = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rlcap" / "hand_landmarker.task"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(dst)
    return dst


@register("mediapipe")
class MediaPipeTracker(HandTracker):
    def __init__(self, hands: list[str] | None = None, stride: int = 1, max_frames: int | None = None,
                 min_detection_confidence: float = 0.5, model_complexity: int = 1, hfov_deg: float = 65.0,
                 K: list | None = None, hand_scale: float = 1.0, max_gap: int = 10, mirrored: bool = False,
                 model_path: str | None = None, **cfg):
        super().__init__(**cfg)
        self.hands = hands or ["left", "right"]
        self.stride, self.max_frames = stride, max_frames
        self.min_det, self.complexity = min_detection_confidence, model_complexity
        self.hfov, self.K, self.hand_scale, self.max_gap = hfov_deg, K, hand_scale, max_gap
        self.mirrored = mirrored
        self.model_path = model_path

    def _detect(self, frames: np.ndarray, fps: float):
        """Per frame: a list of (21 landmarks with .x .y .z, 'Left'/'Right', score). Uses the legacy
        ``mp.solutions`` API when the installed mediapipe still has it, else the Tasks HandLandmarker."""
        import mediapipe as mp

        if hasattr(mp, "solutions"):
            with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                          model_complexity=self.complexity,
                                          min_detection_confidence=self.min_det) as det:
                for f in frames:
                    res = det.process(np.ascontiguousarray(f))
                    yield [(lm.landmark, hd.classification[0].label, hd.classification[0].score)
                           for lm, hd in zip(res.multi_hand_landmarks or [], res.multi_handedness or [])]
            return
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_landmarker_model(self.model_path))),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=self.min_det)
        with vision.HandLandmarker.create_from_options(opts) as det:
            for t, f in enumerate(frames):
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f))
                res = det.detect_for_video(img, int(round(t * 1000.0 / fps)))
                yield [(lm, hd[0].category_name, hd[0].score) for lm, hd in zip(res.hand_landmarks, res.handedness)]

    def track(self, video: str | Path | np.ndarray, fps: float | None = None) -> HandTrack:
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
        for t, hands_t in enumerate(self._detect(frames, fps_out)):
            for lm, label, score in hands_t:
                # MediaPipe labels assume a mirrored (selfie) image; swap them for a world-facing camera
                side = label.lower()
                if not self.mirrored:
                    side = {"left": "right", "right": "left"}[side]
                if side not in self.hands:
                    continue
                k = self.hands.index(side)
                a = np.array([[p.x * w, p.y * h, p.z * w] for p in lm])
                uv[t, k], rz[t, k] = a[:, :2], a[:, 2]
                conf[t, k] = score
        kp = np.full((T, len(self.hands), 21, 3), np.nan)
        for k in range(len(self.hands)):
            kp[:, k] = interpolate_gaps(lift_to_camera(uv[:, k], K, rz[:, k], self.hand_scale), self.max_gap)
        return HandTrack(kp, conf, fps_out, list(self.hands), "camera", "mediapipe", K, (w, h))
