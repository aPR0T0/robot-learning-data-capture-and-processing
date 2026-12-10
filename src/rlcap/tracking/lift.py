"""Lift 2D hand keypoints (pixels) to metric 3D in the camera frame with a hand-size prior.

Depth of the wrist comes from the palm's apparent size (wrist -> middle MCP ~ 9.2 cm on an average adult, scaled
by ``hand_scale``); each bone then gets the depth offset that makes its 3D length match the canonical one
(|dz| = sqrt(L^2 - d_xy^2)). The sign of each offset is ambiguous from one view: fingers are assumed to point away
from the camera (``sign=+1``, the usual egocentric / over-the-table view) unless a relative-z hint is given (models
like MediaPipe and Gemini return one), whose sign is then used per bone.
"""

from __future__ import annotations

import numpy as np

from rlcap.hand import model as H


def lift_to_camera(uv: np.ndarray, K: np.ndarray, rel_z: np.ndarray | None = None, hand_scale: float = 1.0,
                   sign: float = 1.0) -> np.ndarray:
    """uv (T, 21, 2) pixels (NaN = missing) -> (T, 21, 3) metres in the OpenCV camera frame."""
    uv = np.asarray(uv, float)
    T = len(uv)
    out = np.full((T, 21, 3), np.nan)
    Kinv = np.linalg.inv(K)
    L = H.bone_lengths() * hand_scale
    palm = H.PALM_LENGTH * hand_scale
    f = 0.5 * (K[0, 0] + K[1, 1])
    for t in range(T):
        p = uv[t]
        if not np.isfinite(p[[0, 9]]).all():
            continue
        palm_px = np.linalg.norm(p[9] - p[0])
        if palm_px < 1e-3:
            continue
        z0 = f * palm / palm_px
        rays = np.c_[p, np.ones(21)] @ Kinv.T            # z = 1 rays
        q = np.full((21, 3), np.nan)
        q[0] = rays[0] * z0
        for b, (a, c) in enumerate(H.BONES):
            if not (np.isfinite(q[a]).all() and np.isfinite(rays[c]).all()):
                continue
            za = q[a, 2]
            # x/y of the child at the parent's depth, to measure the in-plane length
            dxy = np.linalg.norm(rays[c, :2] * za - q[a, :2])
            dz = np.sqrt(max(L[b] ** 2 - dxy ** 2, 0.0))
            s = sign
            if rel_z is not None and np.isfinite(rel_z[t, [a, c]]).all() and abs(rel_z[t, c] - rel_z[t, a]) > 1e-6:
                s = np.sign(rel_z[t, c] - rel_z[t, a])
            zc = max(za + s * dz, 0.05)
            q[c] = rays[c] * zc
        out[t] = q
    return out
