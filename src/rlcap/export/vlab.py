"""Export to robot-learning (aPR0T0/robot-learning, package vlalab, CLI ``vlab``).

Two outputs, both from one call:

``rig``     a folder vlab's ``data/generic_demo`` reads (``rig.yaml`` + logs + frame folders). vlab then does the rest
            itself (frame selection, keyframes, events, calibration), so this stays correct as vlab evolves:

                vlab run demo_real2sim demo.impl=data/generic_demo demo.spec=<out>/rig.yaml

``bundle``  a ready ``vlab-demo/2`` bundle (``demo.json``, ``trajectory.npz``, ``views/``) written with numpy only, for
            code that loads bundles directly (``vlalab.demo.bundle.load``) or machines without vlab.

Hand demos export TCP poses + widths per gripper (``pose`` / ``width`` logs); ALOHA episodes export the raw 14-D
state with ``robot: aloha`` so vlab runs its own forward kinematics (``state`` logs).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from rlcap.io_video import write_frames

SCHEMA = "vlab-demo/2"


# ----------------------------------------------------------------------------------------------- rig
def write_rig(out: str | Path, *, fps: float, task: str, cameras: dict[str, dict], grippers: dict[str, dict],
              world: str = "", extra: dict | None = None) -> Path:
    """Write a generic rig. ``cameras``: name -> {frames (T, H, W, 3) uint8 | video path, kind, mount, K, T_world_cam};
    ``grippers``: name -> {tcp_pose (T, 6) xyz+rotvec, width (T,)} or {state (T, D), robot, arm}."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spec: dict = {"fps": float(fps), "task": task, "grippers": {}, "cameras": {}}
    if world:
        spec["world"] = world
    for g, d in grippers.items():
        if "state" in d:
            np.save(out / f"{g}_state.npy", np.asarray(d["state"], float))
            spec["grippers"][g] = {"state": {"file": f"{g}_state.npy"}, "robot": d["robot"]}
            if d.get("arm"):
                spec["grippers"][g]["arm"] = d["arm"]
        else:
            np.save(out / f"{g}_tcp.npy", np.asarray(d["tcp_pose"], float))
            np.save(out / f"{g}_width.npy", np.asarray(d["width"], float).reshape(-1, 1))
            spec["grippers"][g] = {"pose": {"file": f"{g}_tcp.npy", "rotation": "rotvec"},
                                   "width": {"file": f"{g}_width.npy"}}
            if d.get("robot"):
                spec["grippers"][g]["robot"] = d["robot"]
    for c, d in cameras.items():
        cs: dict = {"kind": d.get("kind", "static")}
        if d.get("mount"):
            cs["mount"] = d["mount"]
        if isinstance(d.get("frames"), np.ndarray):
            write_frames(out / "frames" / c, d["frames"])
            cs["frames"] = f"frames/{c}"
        else:
            cs["video"] = str(Path(d["video"]).resolve())
        if d.get("K") is not None:
            cs["K"] = np.asarray(d["K"], float).round(4).tolist()
        if d.get("T_world_cam") is not None:
            cs["T_world_cam"] = np.asarray(d["T_world_cam"], float).round(6).tolist()
        spec["cameras"][c] = cs
    if extra:
        spec["rlcap"] = extra
    (out / "rig.yaml").write_text(yaml.safe_dump(spec, sort_keys=False, width=118))
    return out / "rig.yaml"


# ----------------------------------------------------------------------------------------------- bundle
def view_id(camera: str, frame: int) -> str:
    return f"{camera}_{int(frame):05d}"


def _range(x) -> list[float] | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(x.min()), float(x.max())] if x.size else None     # None: the hand was never seen


def write_bundle(out: str | Path, *, fps: float, task: str, grippers: dict[str, dict], cameras: dict[str, dict],
                 source: dict, world: str = "", primary: str | None = None, views_per_camera: int = 24,
                 keyframe: int | None = None) -> Path:
    """A vlab-demo/2 bundle. ``grippers``: name -> {tcp_pose (T, 6), width (T,), joints (T, J) optional, robot};
    ``cameras``: name -> {frames (T, H, W, 3), kind, mount, K, T_world_cam (4x4 or (T, 4, 4))}."""
    from PIL import Image

    out = Path(out)
    (out / "views").mkdir(parents=True, exist_ok=True)
    names = list(grippers)
    primary = primary or names[0]
    n = len(grippers[primary]["width"])
    t = np.arange(n) / float(fps)
    arrays: dict[str, np.ndarray] = {"t": t}
    for g, d in grippers.items():
        arrays[f"tcp_pose__{g}"] = np.asarray(d["tcp_pose"], float)[:n]
        arrays[f"gripper_width__{g}"] = np.asarray(d["width"], float)[:n]
        if d.get("joints") is not None:
            arrays[f"joints__{g}"] = np.asarray(d["joints"], float)[:n]
    arrays["tcp_pose"], arrays["gripper_width"] = arrays[f"tcp_pose__{primary}"], arrays[f"gripper_width__{primary}"]
    key = int(keyframe if keyframe is not None else 0)
    cams, views = [], []
    for c, d in cameras.items():
        fr = d["frames"]
        T = len(fr)
        idx = sorted(set(np.linspace(0, T - 1, min(views_per_camera, T)).round().astype(int).tolist()) | {min(key, T - 1)})
        for f in idx:
            vid = view_id(c, f)
            Image.fromarray(fr[f]).save(out / "views" / f"{vid}.png")
            views.append({"id": vid, "camera": c, "frame": int(f), "image": f"views/{vid}.png"})
        Tc = d.get("T_world_cam")
        if Tc is None:
            arrays[f"T_world_cam__{c}"] = np.full((n, 4, 4), np.nan)
        else:
            Tc = np.asarray(Tc, float)
            arrays[f"T_world_cam__{c}"] = np.tile(Tc, (n, 1, 1)) if Tc.shape == (4, 4) else Tc[:n]
        cams.append({"name": c, "kind": d.get("kind", "static"), "mount": d.get("mount"), "model": "pinhole",
                     "K": None if d.get("K") is None else np.asarray(d["K"], float).tolist(),
                     "size": [int(fr.shape[2]), int(fr.shape[1])],
                     "calibration": {"source": "dataset" if Tc is not None else "none"}})
    meta = {"schema": SCHEMA, "task": task, "source": source, "fps": float(fps), "frames": n,
            "seconds": float(t[-1]) if n else 0.0, "world": world or "rlcap world frame (z up, metres)",
            "primary": primary, "keyframe": key,
            "grippers": [{"name": g, "robot": d.get("robot"),
                          "width_range_m": _range(d["width"])}
                         for g, d in grippers.items()],
            "cameras": cams, "views": views}
    np.savez_compressed(out / "trajectory.npz", **arrays)
    (out / "demo.json").write_text(json.dumps(meta, indent=1))
    return out
