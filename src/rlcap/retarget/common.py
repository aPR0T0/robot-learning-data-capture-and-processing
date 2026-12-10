"""Shared retargeting pieces: frame transforms, a One Euro filter, pose helpers."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def transform_from_cfg(cfg: dict | list | None) -> np.ndarray:
    """4x4 from ``{xyz: [..], rpy_deg: [..]}`` / ``{matrix: 4x4}`` / a 4x4 list / None (identity)."""
    T = np.eye(4)
    if cfg is None:
        return T
    if isinstance(cfg, (list, np.ndarray)):
        return np.asarray(cfg, float).reshape(4, 4)
    if "matrix" in cfg:
        return np.asarray(cfg["matrix"], float).reshape(4, 4)
    T[:3, :3] = Rot.from_euler("xyz", cfg.get("rpy_deg", [0, 0, 0]), degrees=True).as_matrix()
    T[:3, 3] = cfg.get("xyz", [0, 0, 0])
    return T


# OpenCV camera (x right, y down, z forward) -> a z-up world looking forward along +x from the origin
CAMERA_TO_WORLD_DEFAULT = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])


def apply(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def mat_to_pose(T: np.ndarray) -> np.ndarray:
    """(..., 4, 4) -> (..., 6) xyz + rotvec (the vlab-demo/2 TCP convention)."""
    T = np.asarray(T, float)
    R = T[..., :3, :3].reshape(-1, 3, 3)
    ok = np.isfinite(R).all((1, 2))                   # frames with no hand stay NaN (newer scipy raises on NaN)
    rv = np.full((len(R), 3), np.nan)
    if ok.any():
        rv[ok] = Rot.from_matrix(R[ok]).as_rotvec()
    return np.concatenate([T[..., :3, 3], rv.reshape(T.shape[:-2] + (3,))], -1)


def pose_to_mat(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    T = np.zeros(p.shape[:-1] + (4, 4))
    rv = p[..., 3:].reshape(-1, 3)
    ok = np.isfinite(rv).all(1)
    R = np.full((len(rv), 3, 3), np.nan)
    if ok.any():
        R[ok] = Rot.from_rotvec(rv[ok]).as_matrix()
    T[..., :3, :3] = R.reshape(p.shape[:-1] + (3, 3))
    T[..., :3, 3] = p[..., :3]
    T[..., 3, 3] = 1
    return T


class OneEuro:
    """One Euro filter (Casiez et al., CHI 2012) over arrays of any shape; NaN samples pass through and reset."""

    def __init__(self, fps: float, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.dt, self.mc, self.beta, self.dc = 1.0 / fps, min_cutoff, beta, d_cutoff
        self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        r = 2 * np.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        if self.x is None or not np.isfinite(x).all() or not np.isfinite(self.x).all():
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return x
        dx = (x - self.x) / self.dt
        a_d = self._alpha(self.dc, self.dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.mc + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, self.dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


def smooth(seq: np.ndarray, fps: float, min_cutoff: float = 1.0, beta: float = 0.05) -> np.ndarray:
    f = OneEuro(fps, min_cutoff, beta)
    return np.stack([f(x) for x in seq])


def smooth_rotations(R: np.ndarray, fps: float, min_cutoff: float = 1.0, beta: float = 0.05) -> np.ndarray:
    """Filter (T, 3, 3) rotations by filtering their 6D (first two columns) representation and re-orthonormalising."""
    six = smooth(R[:, :, :2].reshape(len(R), 6), fps, min_cutoff, beta).reshape(-1, 3, 2)
    a = six[:, :, 0] / np.linalg.norm(six[:, :, 0], axis=-1, keepdims=True)
    b = six[:, :, 1] - (a * six[:, :, 1]).sum(-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -1)
