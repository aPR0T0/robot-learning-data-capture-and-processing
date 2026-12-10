"""The 21-keypoint hand (MANO / MediaPipe order), its palm frame, and a small parametric hand used for synthetic
data, 2D->3D lifting priors and tests.

    0 wrist
    1-4   thumb   CMC MCP IP  TIP
    5-8   index   MCP PIP DIP TIP
    9-12  middle  MCP PIP DIP TIP
    13-16 ring    MCP PIP DIP TIP
    17-20 pinky   MCP PIP DIP TIP

Palm frame (right-handed, metres): origin at the wrist, +y towards the middle MCP (forward), +x from the pinky MCP
towards the index MCP (for a right hand; mirrored for a left hand so both hands share the convention), +z = x × y
(the back of a right hand). Fingers flex towards -z.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Rot

NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
FINGERS = {"thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12], "ring": [13, 14, 15, 16],
           "pinky": [17, 18, 19, 20]}
TIPS = [4, 8, 12, 16, 20]
PARENT = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
BONES = [(PARENT[i], i) for i in range(1, 21)]

# An average adult hand (m): base of each finger in the palm frame and its phalanx lengths.
BASES = {
    "thumb": np.array([0.020, 0.025, -0.012]),
    "index": np.array([0.025, 0.090, 0.0]),
    "middle": np.array([0.003, 0.092, 0.0]),
    "ring": np.array([-0.017, 0.085, 0.0]),
    "pinky": np.array([-0.035, 0.075, 0.0]),
}
LENGTHS = {
    "thumb": [0.040, 0.033, 0.028],
    "index": [0.045, 0.025, 0.022],
    "middle": [0.050, 0.030, 0.024],
    "ring": [0.046, 0.028, 0.022],
    "pinky": [0.036, 0.020, 0.019],
}
THUMB_RPY = [0.0, 0.6, -0.9]
PALM_LENGTH = float(np.linalg.norm(BASES["middle"]))   # wrist -> middle MCP


def bone_lengths() -> np.ndarray:
    """(20,) canonical bone lengths, in BONES order."""
    kp = hand_fk(np.zeros((5, 3)))
    return np.array([np.linalg.norm(kp[c] - kp[p]) for p, c in BONES])


def hand_fk(curl: np.ndarray | float, spread: float = 0.0, T_world_palm: np.ndarray | None = None,
            side: str = "right", scale: float = 1.0) -> np.ndarray:
    """(21, 3) keypoints of the parametric hand.

    ``curl``: (5, 3) flexion (rad) per finger joint (thumb: CMC, MCP, IP), or a scalar applied to all joints.
    ``spread``: finger abduction (rad), fanning the four fingers apart. ``T_world_palm``: 4x4 palm pose.
    """
    c = np.broadcast_to(np.asarray(curl, float), (5, 3)) if np.ndim(curl) < 2 else np.asarray(curl, float)
    kp = np.zeros((21, 3))
    fan = {"index": 1.0, "middle": 0.0, "ring": -1.0, "pinky": -2.0}
    for fi, (name, idx) in enumerate(FINGERS.items()):
        if name == "thumb":
            # the thumb points forward-outward, rolled towards the palm, and curls across it
            R = Rot.from_euler("xyz", THUMB_RPY).as_matrix()   # URDF rpy: Rz(-0.9) Ry(0.6)
        else:
            R = Rot.from_euler("z", -spread * fan[name]).as_matrix()
        p = BASES[name]
        kp[idx[0]] = p           # thumb CMC / finger MCP
        for j, L in enumerate(LENGTHS[name]):
            R = R @ Rot.from_euler("x", -c[fi, j]).as_matrix()   # flex towards -z (the palm side)
            p = p + R @ np.array([0.0, L, 0.0])
            kp[idx[j + 1]] = p
    kp *= scale
    if side == "left":
        kp[:, 0] *= -1.0
    if T_world_palm is not None:
        kp = kp @ T_world_palm[:3, :3].T + T_world_palm[:3, 3]
    return kp


def palm_frame(kp: np.ndarray, side: str = "right") -> np.ndarray:
    """4x4 palm pose(s) from keypoints (..., 21, 3): see the module docstring for the axes."""
    kp = np.asarray(kp, float)
    o = kp[..., 0, :]
    y = _unit(kp[..., 9, :] - o)
    lat = kp[..., 5, :] - kp[..., 17, :]
    if side == "left":
        lat = -lat
    x = _unit(lat - (lat * y).sum(-1, keepdims=True) * y)
    z = np.cross(x, y)
    T = np.zeros(kp.shape[:-2] + (4, 4))
    T[..., :3, 0], T[..., :3, 1], T[..., :3, 2], T[..., :3, 3], T[..., 3, 3] = x, y, z, o, 1.0
    return T


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
