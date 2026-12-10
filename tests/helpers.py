"""Test helpers: a tiny glTF writer for an animated Mixamo-style hand rig, and a projector for fake 2D trackers."""

from __future__ import annotations

import json
import struct

import numpy as np

from rlcap.hand import model as H

MIXAMO = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "pinky": "Pinky"}


def hand_rig_glb(kp_seq: np.ndarray, fps: float, side: str = "Right", nested: bool = True) -> bytes:
    """A .glb whose nodes are a wrist + 4 bones per finger, animated so their world positions equal ``kp_seq``
    (T, 21, 3) given in a Y-up frame. ``nested`` builds the real parent chain (child translations relative to the
    parent), otherwise every bone is a root with world translations."""
    T = len(kp_seq)
    nodes, chans = [], []
    times = (np.arange(T) / fps).astype(np.float32)

    def add(name, parent_idx, idx_kp):
        nodes.append({"name": name, "translation": [0, 0, 0], "children": []})
        i = len(nodes) - 1
        if parent_idx is not None:
            nodes[parent_idx]["children"].append(i)
        par_kp = H.PARENT[idx_kp] if (nested and parent_idx is not None) else None
        tr = kp_seq[:, idx_kp] - (kp_seq[:, par_kp] if par_kp is not None and par_kp >= 0 else 0.0)
        chans.append((i, tr.astype(np.float32)))
        return i

    root = {"name": "Armature", "children": []}
    nodes.append(root)
    w = add(f"mixamorig:{side}Hand", 0 if nested else None, 0)
    if not nested:
        root["children"].append(w)
    for f, idx in H.FINGERS.items():
        parent = w
        for k, j in enumerate(idx):
            parent_arg = parent if nested else None
            i = add(f"mixamorig:{side}Hand{MIXAMO[f]}{k + 1}", parent_arg, j)
            if not nested:
                root["children"].append(i)
            parent = i
    for n in nodes:
        if not n["children"]:
            n.pop("children")
    # buffers: times, then one translation track per channel
    blobs = [times.tobytes()] + [c[1].tobytes() for c in chans]
    views, accessors, off = [], [], 0
    for b in blobs:
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b)})
        off += len(b)
    accessors.append({"bufferView": 0, "componentType": 5126, "count": T, "type": "SCALAR",
                      "min": [float(times[0])], "max": [float(times[-1])]})
    samplers, channels = [], []
    for k, (node, _) in enumerate(chans):
        accessors.append({"bufferView": k + 1, "componentType": 5126, "count": T, "type": "VEC3"})
        samplers.append({"input": 0, "output": k + 1, "interpolation": "LINEAR"})
        channels.append({"sampler": k, "target": {"node": node, "path": "translation"}})
    gltf = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "scene": 0, "nodes": nodes,
            "buffers": [{"byteLength": off}], "bufferViews": views, "accessors": accessors,
            "animations": [{"samplers": samplers, "channels": channels}]}
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    binb = b"".join(blobs)
    binb += b"\0" * (-len(binb) % 4)
    total = 12 + 8 + len(js) + 8 + len(binb)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(js), b"JSON") + js
            + struct.pack("<I4s", len(binb), b"BIN\x00") + binb)


def project(kp_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    uvw = kp_cam @ K.T
    return uvw[..., :2] / uvw[..., 2:]


def camera_hand_sequence(T: int = 40, depth: float = 0.5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(T, 21, 3) right-hand keypoints in an OpenCV camera frame (back of the hand to the camera, fingers up, pinching),
    and the closure (T,)."""
    rng = np.random.default_rng(seed)
    c = 0.5 - 0.5 * np.cos(np.linspace(0, 2 * np.pi, T))
    out = np.zeros((T, 21, 3))
    for t in range(T):
        curl = np.zeros((5, 3))
        curl[0] = [0.2 + 0.5 * c[t], 0.15 + 0.35 * c[t], 0.1 + 0.3 * c[t]]
        curl[1] = [0.35 + 0.45 * c[t], 0.35 + 0.5 * c[t], 0.2 + 0.35 * c[t]]
        curl[2:] = 0.3
        Tp = np.eye(4)
        # palm frame: x (lateral) -> camera x, y (fingers) -> camera -y (up), z (back of hand) -> the camera
        Tp[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
        Tp[:3, 3] = [0.02 * np.sin(t / 5), 0.05, depth] + rng.normal(0, 0.0005, 3)
        out[t] = H.hand_fk(curl, 0.0, Tp)
    return out, c
