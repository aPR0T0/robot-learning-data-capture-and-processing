"""ALOHA episodes on disk: the HDF5 layout ACT / ALOHA / LeRobot's ALOHA converters read.

    /observations/qpos            (T, 14)   left [6 joints, gripper 0..1] + right [...]
    /observations/qvel            (T, 14)
    /observations/effort          (T, 14)
    /observations/images/<cam>    (T, H, W, 3) uint8, or (T, L) JPEG bytes padded to L when attrs["compress"]
    /action                       (T, 14)   the leader arms (the follower command)
    /compress_len                 (n_cams, T) JPEG lengths when compressed (ALOHA 2 convention)
    /timestamps                   (T,) seconds from the episode start   (rlcap extension)
    attrs: sim=False, compress, fps, task, camera_names, arm_names  (fps / task / names: rlcap extensions)

Without h5py the same arrays go to an .npz with the same keys ("observations/qpos", ...).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def write_episode(path: str | Path, data: dict, fps: float, task: str = "", compress: bool = True,
                  jpeg_quality: int = 90) -> Path:
    """``data``: qpos, qvel, effort, action (T, 14), timestamps (T,), images {cam: (T, H, W, 3)}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cams = list(data["images"])
    imgs, clen = {}, None
    if compress:
        from rlcap.io_video import encode_jpeg

        enc = {c: [encode_jpeg(f, jpeg_quality) for f in data["images"][c]] for c in cams}
        L = max((len(b) for c in cams for b in enc[c]), default=1)
        clen = np.array([[len(b) for b in enc[c]] for c in cams], np.int64)
        for c in cams:
            a = np.zeros((len(enc[c]), L), np.uint8)
            for i, b in enumerate(enc[c]):
                a[i, : len(b)] = np.frombuffer(b, np.uint8)
            imgs[c] = a
    else:
        imgs = {c: np.asarray(data["images"][c], np.uint8) for c in cams}
    attrs = {"sim": False, "compress": bool(compress), "fps": float(fps), "task": task,
             "camera_names": json.dumps(cams), "arm_names": json.dumps(data.get("arm_names", ["left", "right"]))}
    try:
        import h5py
    except ImportError:
        h5py = None
    if h5py is not None and path.suffix in (".hdf5", ".h5"):
        with h5py.File(path, "w", rdcc_nbytes=1024 ** 2 * 2) as f:
            for k, v in attrs.items():
                f.attrs[k] = v
            obs = f.create_group("observations")
            for k in ("qpos", "qvel", "effort"):
                obs.create_dataset(k, data=np.asarray(data[k], np.float32))
            im = obs.create_group("images")
            for c in cams:
                chunks = (1,) + imgs[c].shape[1:]
                im.create_dataset(c, data=imgs[c], chunks=chunks)
            f.create_dataset("action", data=np.asarray(data["action"], np.float32))
            f.create_dataset("timestamps", data=np.asarray(data["timestamps"], np.float64))
            if clen is not None:
                f.create_dataset("compress_len", data=clen)
        return path
    path = path.with_suffix(".npz")
    arrays = {f"observations/{k}": np.asarray(data[k], np.float32) for k in ("qpos", "qvel", "effort")}
    arrays.update({f"observations/images/{c}": imgs[c] for c in cams})
    arrays.update(action=np.asarray(data["action"], np.float32), timestamps=np.asarray(data["timestamps"]),
                  attrs=np.array(json.dumps(attrs)))
    if clen is not None:
        arrays["compress_len"] = clen
    np.savez(path, **arrays)
    return path


def read_episode(path: str | Path, decode: bool = True) -> dict:
    """{qpos, qvel, effort, action, timestamps, images {cam: (T, H, W, 3)}, fps, task, camera_names}."""
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        attrs = json.loads(str(z["attrs"]))
        get = {k: z[k] for k in z.files}
    else:
        import h5py

        with h5py.File(path, "r") as f:
            attrs = dict(f.attrs)
            get = {}
            f.visititems(lambda k, v: get.__setitem__(k, v[()]) if isinstance(v, h5py.Dataset) else None)
    cams = json.loads(attrs["camera_names"]) if "camera_names" in attrs else \
        sorted(k.split("/")[-1] for k in get if k.startswith("observations/images/"))
    images = {c: get[f"observations/images/{c}"] for c in cams}
    if bool(attrs.get("compress", False)) and decode:
        import io

        from PIL import Image

        clen = get.get("compress_len")
        for ci, c in enumerate(cams):
            out = []
            for i, row in enumerate(images[c]):
                n = int(clen[ci, i]) if clen is not None else len(row)
                out.append(np.asarray(Image.open(io.BytesIO(row[:n].tobytes())).convert("RGB")))
            images[c] = np.stack(out)
    T = len(get["action"])
    fps = float(attrs.get("fps", 50.0))
    return {"qpos": get["observations/qpos"], "qvel": get["observations/qvel"],
            "effort": get["observations/effort"], "action": get["action"],
            "timestamps": get.get("timestamps", np.arange(T) / fps), "images": images, "fps": fps,
            "task": str(attrs.get("task", "")), "camera_names": cams, "compress": bool(attrs.get("compress", False))}
