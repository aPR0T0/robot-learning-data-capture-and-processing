"""Nano Banana 3 (Google Gemini image model) as a hand + finger keypoint tracker.

Gemini models answer spatial questions with points in a 0-1000 normalised ``[y, x]`` grid. We send keyframes (every
``stride``-th frame, several in flight at once), ask for the 21 keypoints of each hand in MANO order plus a relative
depth per point, parse the JSON, interpolate the frames in between, and lift to metric 3D with the hand-size prior
(tracking/lift.py).

Model ids: ``model`` takes a Gemini model id or an alias below. "Nano Banana 3" resolves to ``$RLCAP_NANOBANANA3_MODEL``
when set, otherwise to the newest Nano Banana id this package knows (Gemini 3 Pro Image); point it at the new id the
day it ships, with no code change: ``rlcap track video.mp4 --tracker nanobanana3 model=<id>``.

Auth: ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY`` (AI Studio), or Vertex AI via ``vertexai: true`` + ``project``/``location``
(application default credentials).
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from rlcap.hand.model import NAMES
from rlcap.io_video import default_K, encode_jpeg, read_video
from rlcap.tracking.base import HandTracker, register
from rlcap.tracking.lift import lift_to_camera
from rlcap.tracking.schema import HandTrack, interpolate_gaps

ALIASES = {
    "nano-banana": "gemini-2.5-flash-image",
    "nano-banana-pro": "gemini-3-pro-image-preview",
    "nano-banana-3": None,   # resolved at run time (env var, then the newest known id)
}
NEWEST_KNOWN = "gemini-3-pro-image-preview"

PROMPT = """You are a precise hand pose estimator for robot learning.
Find every human hand in the image. For each hand return its side as seen from the person ("left" or "right")
and exactly 21 keypoints in this order: {names}.
Each keypoint is [y, x] normalised to 0-1000 (y down, x right) plus "z": the depth of that keypoint relative to the
wrist in the same units (negative = closer to the camera). Estimate occluded keypoints from hand anatomy.
Reply with JSON only: {{"hands": [{{"side": "right", "keypoints": [[y, x], ...21], "z": [21 numbers],
"confidence": 0-1}}]}}. If no hand is visible reply {{"hands": []}}."""


def resolve_model(model: str) -> str:
    if model in ALIASES:
        return ALIASES[model] or os.environ.get("RLCAP_NANOBANANA3_MODEL", NEWEST_KNOWN)
    return model


def parse_response(text: str, width: int, height: int) -> list[dict]:
    """Model text -> [{side, uv (21, 2) px, z (21,) px-ish, confidence}]; tolerant of code fences and junk."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return []
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for h in d.get("hands", []):
        kp = np.asarray(h.get("keypoints", []), float)
        if kp.shape != (21, 2):
            continue
        uv = np.c_[kp[:, 1] / 1000.0 * width, kp[:, 0] / 1000.0 * height]
        z = np.asarray(h.get("z", [np.nan] * 21), float)
        z = z / 1000.0 * width if z.shape == (21,) else np.full(21, np.nan)
        side = str(h.get("side", "right")).lower()
        out.append({"side": "left" if side.startswith("l") else "right", "uv": uv, "z": z,
                    "confidence": float(h.get("confidence", 0.8))})
    return out


@register("nanobanana")
class NanoBananaTracker(HandTracker):
    def __init__(self, model: str = "nano-banana-3", hands: list[str] | None = None, stride: int = 3,
                 max_frames: int | None = None, concurrency: int = 8, image_max_side: int = 1024,
                 hfov_deg: float = 65.0, K: list | None = None, hand_scale: float = 1.0, max_gap: int = 30,
                 temperature: float = 0.0, vertexai: bool = False, project: str | None = None,
                 location: str = "global", api_key_env: str = "GEMINI_API_KEY",
                 call: Callable[[bytes, str], str] | None = None, **cfg):
        super().__init__(**cfg)
        self.model = resolve_model(model)
        self.hands = hands or ["left", "right"]
        self.stride, self.max_frames, self.concurrency = stride, max_frames, concurrency
        self.image_max_side, self.hfov, self.K = image_max_side, hfov_deg, K
        self.hand_scale, self.max_gap, self.temperature = hand_scale, max_gap, temperature
        self.vertexai, self.project, self.location, self.api_key_env = vertexai, project, location, api_key_env
        self._call = call or self._gemini_call
        self._client = None

    # ----------------------------------------------------------------------------------- the API call
    def _gemini_call(self, jpeg: bytes, prompt: str) -> str:
        from google import genai
        from google.genai import types

        if self._client is None:
            if self.vertexai:
                self._client = genai.Client(vertexai=True, project=self.project, location=self.location)
            else:
                key = os.environ.get(self.api_key_env) or os.environ.get("GOOGLE_API_KEY")
                if not key:
                    raise RuntimeError(f"set {self.api_key_env} (or GOOGLE_API_KEY), or use vertexai=true")
                self._client = genai.Client(api_key=key)
        resp = self._client.models.generate_content(
            model=self.model,
            contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt],
            config=types.GenerateContentConfig(temperature=self.temperature, response_modalities=["TEXT"]),
        )
        return resp.text or ""

    # ----------------------------------------------------------------------------------- tracking
    def track(self, video: str | Path | np.ndarray, fps: float | None = None) -> HandTrack:
        if isinstance(video, np.ndarray):
            frames, vfps = video, fps or 30.0
        else:
            frames, vfps = read_video(video, 1, self.max_frames)
            vfps = fps or vfps
        T, h, w = frames.shape[:3]
        keys = list(range(0, T, self.stride))
        if keys[-1] != T - 1:
            keys.append(T - 1)
        s = min(1.0, self.image_max_side / max(h, w))
        prompt = PROMPT.format(names=", ".join(NAMES))

        def one(i):
            img = frames[i]
            if s < 1.0:
                from PIL import Image

                img = np.asarray(Image.fromarray(img).resize((int(w * s), int(h * s))))
            return i, parse_response(self._call(encode_jpeg(img), prompt), w, h)

        H = len(self.hands)
        uv = np.full((T, H, 21, 2), np.nan)
        rz = np.full((T, H, 21), np.nan)
        conf = np.zeros((T, H, 21))
        with ThreadPoolExecutor(self.concurrency) as ex:
            for i, found in ex.map(one, keys):
                for d in found:
                    if d["side"] in self.hands:
                        k = self.hands.index(d["side"])
                        uv[i, k], rz[i, k], conf[i, k] = d["uv"], d["z"], d["confidence"]
        K = np.asarray(self.K, float) if self.K is not None else default_K(w, h, self.hfov)
        kp = np.full((T, H, 21, 3), np.nan)
        for k in range(H):
            # keyframes -> every frame (2D), then lift
            u = interpolate_gaps(uv[:, k], self.max_gap)
            z = interpolate_gaps(rz[:, k][..., None], self.max_gap)[..., 0]
            kp[:, k] = lift_to_camera(u, K, z, self.hand_scale)
            c = conf[:, k].copy()
            c[np.isfinite(kp[:, k]).all((-1, -2))[:, None] & (c == 0)] = 0.5    # interpolated frames
            conf[:, k] = c
        return HandTrack(kp, conf, vfps, list(self.hands), "camera", f"nanobanana:{self.model}", K, (w, h),
                         {"keyframes": keys})
