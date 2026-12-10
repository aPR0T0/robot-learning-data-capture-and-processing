"""Human hand -> parallel-jaw gripper: a TCP pose (the vlab-demo/2 convention) and a jaw width per frame.

    position     the pinch point: midway between the thumb tip and the index tip (+ ``tcp_offset`` in the TCP frame)
    orientation  z (approach) = the palm's forward axis (wrist -> middle MCP); x (closing direction) = the palm normal
                 (the thumb closes onto the index across it); y = z × x
    width        the thumb-index tip distance mapped linearly from [pinch.closed_m, pinch.open_m] onto
                 [width.min, width.max] (and onto ``state_range`` for robots that log a normalised gripper, e.g. ALOHA)

Everything is moved into the robot's world by ``frame.T_world_src`` (camera tracks default to a camera at the origin
looking along +x, z up) and smoothed with a One Euro filter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rlcap.hand import model as H
from rlcap.retarget.common import CAMERA_TO_WORLD_DEFAULT, apply, mat_to_pose, smooth, smooth_rotations, \
    transform_from_cfg
from rlcap.tracking.schema import HandTrack


@dataclass
class RetargetResult:
    fps: float
    robot: str
    grippers: dict[str, dict] = field(default_factory=dict)   # name -> {tcp_pose, width, valid, state, side}
    joints: dict[str, dict] = field(default_factory=dict)     # name -> {q (T, J), names, valid, fingertips}
    meta: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        for d in list(self.grippers.values()) + list(self.joints.values()):
            return len(d["valid"])
        return 0


def world_transform(track: HandTrack, frame_cfg: dict | None) -> np.ndarray:
    frame_cfg = frame_cfg or {}
    if "T_world_src" in frame_cfg and frame_cfg["T_world_src"] is not None:
        return transform_from_cfg(frame_cfg["T_world_src"])
    if track.frame == "camera":
        T = CAMERA_TO_WORLD_DEFAULT.copy()
        T[:3, 3] = frame_cfg.get("camera_xyz", [0.0, 0.0, 0.0])
        return T
    return np.eye(4)


class GripperRetargeter:
    def __init__(self, name: str = "gripper", hands: dict | None = None, width: dict | None = None,
                 pinch: dict | None = None, state_range: list | None = None, tcp_offset: dict | None = None,
                 frame: dict | None = None, smoothing: dict | None = None, min_conf: float = 0.3, **_):
        self.name = name
        self.hands = hands or {"main": "right"}                    # robot gripper name -> human hand side
        self.wmin, self.wmax = (width or {}).get("min", 0.0), (width or {}).get("max", 0.08)
        self.p_closed, self.p_open = (pinch or {}).get("closed_m", 0.02), (pinch or {}).get("open_m", 0.085)
        self.state_range = state_range
        self.T_off = transform_from_cfg(tcp_offset)
        self.frame = frame or {}
        self.smoothing = {"min_cutoff": 2.5, "beta": 10.0, **(smoothing or {})}
        self.min_conf = min_conf

    def closure(self, kp: np.ndarray) -> np.ndarray:
        """0 (open) .. 1 (closed) from the thumb-index tip distance."""
        d = np.linalg.norm(kp[..., 4, :] - kp[..., 8, :], axis=-1)
        return np.clip((self.p_open - d) / (self.p_open - self.p_closed), 0.0, 1.0)

    def tcp_frames(self, kp: np.ndarray, side: str) -> np.ndarray:
        P = H.palm_frame(kp, side)
        T = np.zeros_like(P)
        T[..., :3, 0] = P[..., :3, 2]           # x: closing direction = palm normal
        T[..., :3, 1] = P[..., :3, 0]           # y = z × x
        T[..., :3, 2] = P[..., :3, 1]           # z: approach = palm forward
        T[..., :3, 3] = 0.5 * (kp[..., 4, :] + kp[..., 8, :])
        T[..., 3, 3] = 1
        return T @ self.T_off

    def __call__(self, track: HandTrack) -> RetargetResult:
        Tw = world_transform(track, self.frame)
        res = RetargetResult(track.fps, self.name, meta={"T_world_src": Tw.tolist(), "source": track.source})
        for g, side in self.hands.items():
            kp = apply(Tw, track.hand(side))
            valid = track.visible(side, self.min_conf)
            Tt = self.tcp_frames(kp, side)
            c = self.closure(kp)
            # hold the last good value through dropouts (first good value before the first one)
            Tt, c = _hold(Tt, valid), _hold(c, valid)
            if self.smoothing.get("enabled", True) and valid.any():
                Tt[:, :3, 3] = smooth(Tt[:, :3, 3], track.fps, self.smoothing["min_cutoff"], self.smoothing["beta"])
                Tt[:, :3, :3] = smooth_rotations(Tt[:, :3, :3], track.fps, self.smoothing["min_cutoff"],
                                                 self.smoothing["beta"])
                c = smooth(c[:, None], track.fps, self.smoothing["min_cutoff"] * 2, self.smoothing["beta"])[:, 0]
            width = self.wmax - c * (self.wmax - self.wmin)
            d = {"tcp_pose": mat_to_pose(Tt), "width": width, "closure": c, "valid": valid, "side": side}
            if self.state_range:
                lo, hi = self.state_range
                d["state"] = lo + (1 - c) * (hi - lo)     # open = hi (ALOHA: 1 open, 0 closed)
            res.grippers[g] = d
        return res


def _hold(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    x = np.array(x, float)
    if not valid.any():
        return x
    idx = np.where(valid, np.arange(len(valid)), -1)
    idx = np.maximum.accumulate(idx)
    first = int(np.flatnonzero(valid)[0])
    idx[idx < 0] = first
    return x[idx]
