"""Read an animated skeleton from a .glb (glTF 2.0 binary) and turn its hand bones into 21-keypoint tracks.

Numpy only: parse the JSON + BIN chunks, sample every animation channel (LINEAR / STEP, rotations by normalised
lerp of the shortest-arc quaternions) at a fixed rate, run forward kinematics over the node tree, then map bone
names to MANO keypoints. Names are matched by tokens (side, finger, index) so Mixamo (``LeftHandIndex1``), Unreal
(``index_01_l``), Blender (``f_index.01.L``) and similar rigs all resolve; ``name_map`` overrides any of them.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np

from rlcap.hand.model import FINGERS

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path_or_bytes: str | Path | bytes) -> tuple[dict, bytes]:
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    magic, _version, _length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError("not a .glb file")
    off, gltf, binc = 12, None, b""
    while off < len(data):
        n, typ = struct.unpack_from("<I4s", data, off)
        chunk = data[off + 8: off + 8 + n]
        if typ == b"JSON":
            gltf = json.loads(chunk.decode())
        elif typ == b"BIN\x00":
            binc = chunk
        off += 8 + n
    return gltf, binc


def accessor(gltf: dict, binc: bytes, i: int) -> np.ndarray:
    a = gltf["accessors"][i]
    bv = gltf["bufferViews"][a["bufferView"]]
    dt = np.dtype(_CT[a["componentType"]])
    nc = _NC[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    if stride and stride != dt.itemsize * nc:
        rows = [np.frombuffer(binc, dt, nc, start + r * stride) for r in range(a["count"])]
        arr = np.stack(rows)
    else:
        arr = np.frombuffer(binc, dt, a["count"] * nc, start).reshape(a["count"], nc)
    arr = arr.astype(float)
    if a.get("normalized"):
        arr = arr / np.iinfo(dt).max
    return arr


def _quat_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (q / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def _sample(times: np.ndarray, values: np.ndarray, t: np.ndarray, path: str, interp: str) -> np.ndarray:
    if interp == "CUBICSPLINE":            # [in-tangent, value, out-tangent] per key: keep the values
        values = values.reshape(len(times), 3, -1)[:, 1]
    if len(times) == 1:
        return np.repeat(values[:1], len(t), 0)
    idx = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    t0, t1 = times[idx], times[idx + 1]
    a = np.clip((t - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)[:, None]
    if interp == "STEP":
        a = (a >= 1.0).astype(float)
    v0, v1 = values[idx], values[idx + 1]
    if path == "rotation":
        v1 = np.where((v0 * v1).sum(-1, keepdims=True) < 0, -v1, v1)
        v = (1 - a) * v0 + a * v1
        return v / np.linalg.norm(v, axis=-1, keepdims=True)
    return (1 - a) * v0 + a * v1


def sample_skeleton(gltf: dict, binc: bytes, fps: float, animation: int = 0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """{node name: (T, 3) world position} for every named node, and the sample times."""
    nodes = gltf["nodes"]
    N = len(nodes)
    trs = []
    for n in nodes:
        if "matrix" in n:
            M = np.asarray(n["matrix"], float).reshape(4, 4).T      # glTF matrices are column-major
            trs.append({"matrix": M})
        else:
            trs.append({"translation": np.asarray(n.get("translation", [0, 0, 0]), float),
                        "rotation": np.asarray(n.get("rotation", [0, 0, 0, 1]), float),
                        "scale": np.asarray(n.get("scale", [1, 1, 1]), float)})
    anims = gltf.get("animations", [])
    tmax = 0.0
    chans = []
    if anims:
        an = anims[animation]
        for ch in an["channels"]:
            s = an["samplers"][ch["sampler"]]
            times = accessor(gltf, binc, s["input"])[:, 0]
            vals = accessor(gltf, binc, s["output"])
            tmax = max(tmax, float(times[-1]))
            chans.append((ch["target"].get("node"), ch["target"]["path"], times, vals, s.get("interpolation", "LINEAR")))
    t = np.arange(0.0, tmax + 1e-9, 1.0 / fps) if tmax > 0 else np.zeros(1)
    T = len(t)
    local = {}
    for i in range(N):
        if "matrix" in trs[i]:
            local[i] = {"matrix": trs[i]["matrix"]}
        else:
            local[i] = {k: np.repeat(v[None], T, 0) for k, v in trs[i].items()}
    for node, path, times, vals, interp in chans:
        if node is None or path not in ("translation", "rotation", "scale") or "matrix" in local[node]:
            continue
        local[node][path] = _sample(times, vals, t, path, interp)

    def mat(i):
        if "matrix" in local[i]:
            return np.repeat(local[i]["matrix"][None], T, 0)
        M = np.zeros((T, 4, 4))
        M[:, :3, :3] = _quat_mat(local[i]["rotation"]) * local[i]["scale"][:, None, :]
        M[:, :3, 3] = local[i]["translation"]
        M[:, 3, 3] = 1
        return M

    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    world: dict[int, np.ndarray] = {}

    def W(i):
        if i not in world:
            world[i] = mat(i) if i not in parent else W(parent[i]) @ mat(i)
        return world[i]

    out = {}
    for i, n in enumerate(nodes):
        if "name" in n:
            out[n["name"]] = W(i)[:, :3, 3]
    return out, t


# ----------------------------------------------------------------------------------- bone names -> MANO
_FINGER_WORDS = {"thumb": "thumb", "index": "index", "middle": "middle", "ring": "ring", "pinky": "pinky",
                 "little": "pinky", "pinkie": "pinky", "pinkey": "pinky", "small": "pinky"}


def _tokens(name: str) -> list[str]:
    name = re.sub(r"^.*[:|]", "", name)                       # namespaces (mixamorig:LeftHand)
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    name = re.sub(r"([A-Za-z])(\d)", r"\1 \2", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", name.lower()) if t]


def classify(name: str) -> tuple[str | None, str | None, int | None]:
    """(side, finger | "wrist", index) of a bone name, or Nones."""
    tk = _tokens(name)
    side = None
    if "left" in tk or "l" in tk or (tk and tk[0] in ("l",)):
        side = "left"
    if "right" in tk or "r" in tk:
        side = "right"
    finger = next((_FINGER_WORDS[t] for t in tk if t in _FINGER_WORDS), None)
    num = next((int(t) for t in tk if t.isdigit()), None)
    if finger is None and ("hand" in tk or "wrist" in tk) and not any(t in tk for t in ("ik", "pole", "target")):
        finger = "wrist"
    if finger is None:
        finger = next((_FINGER_WORDS[k] for k in _FINGER_WORDS for t in tk if t.startswith(k)), None)
    return side, finger, num


def hand_keypoints(positions: dict[str, np.ndarray], side: str, name_map: dict | None = None) -> np.ndarray | None:
    """(T, 21, 3) from named bone positions; None when the rig has no hand for ``side``.

    For each finger the bones are ordered by their index; the last one may be an end site. With 4 bones they map to
    the 4 MANO points (thumb: CMC MCP IP TIP; fingers: MCP PIP DIP TIP); with 3, the tip is extrapolated by the last
    bone's length (rigs without end bones)."""
    T = len(next(iter(positions.values())))
    kp = np.full((T, 21, 3), np.nan)
    name_map = name_map or {}
    groups: dict[str, list[tuple[int, str]]] = {}
    wrist = None
    for n in positions:
        s, f, k = classify(n)
        if s != side or f is None:
            continue
        if f == "wrist":
            # prefer the plainest name (LeftHand over LeftHandIK)
            if wrist is None or len(n) < len(wrist):
                wrist = n
        else:
            groups.setdefault(f, []).append((k if k is not None else 0, n))
    if "wrist" in name_map:
        wrist = name_map["wrist"]
    if wrist is None:
        return None
    kp[:, 0] = positions[wrist]
    for f, idx in FINGERS.items():
        explicit = name_map.get(f)
        bones = explicit if explicit else [n for _, n in sorted(groups.get(f, []))]
        bones = [b for b in bones if b in positions]
        if not bones:
            continue
        pts = [positions[b] for b in bones][:4]
        if len(pts) == 3:
            pts.append(pts[2] + (pts[2] - pts[1]))
        if len(pts) == 2:
            pts = [pts[0], pts[1], pts[1] + (pts[1] - pts[0]), pts[1] + 2 * (pts[1] - pts[0])]
        for j, p in zip(idx, pts):
            kp[:, j] = p
    return kp


Y_UP_TO_Z_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
