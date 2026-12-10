"""One-call entry points: what robot-learning (or any training repo) imports.

    from rlcap import api

    # human video -> hand tracks -> robot actions -> a demo robot-learning reads
    out = api.human_video_to_demo("pick.mp4", "runs/pick", tracker="cartwheel", robot="aloha_gripper")
    out = api.human_video_to_demo("pick.mp4", "runs/pick", tracker="nanobanana3", robot="dex5")

    # ALOHA teleop episode -> the same demo format (vlab does the forward kinematics)
    out = api.aloha_episode_to_demo("data/cups/episode_0.hdf5", "runs/cups0")

    # record with the flash recorder
    paths = api.collect("aloha", n=10, seconds=20, out="data/cups", task="put the cup on the plate")

Each demo folder holds ``rig.yaml`` (for ``vlab run demo_real2sim demo.impl=data/generic_demo demo.spec=...``),
``bundle/`` (a vlab-demo/2 bundle), ``track.npz`` (the hand tracks) and ``retarget.npz`` (every retargeted array).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rlcap.retarget import RetargetResult, make_retargeter
from rlcap.tracking import HandTrack, make_tracker


def track(video: str | Path | np.ndarray, tracker: str | dict = "nanobanana3", overrides=None,
          fps: float | None = None) -> HandTrack:
    return make_tracker(tracker, overrides).track(video, fps)


def retarget(track: HandTrack, robot: str | dict = "aloha_gripper", overrides=None) -> RetargetResult:
    return make_retargeter(robot, overrides)(track)


def save_retarget(res: RetargetResult, path: str | Path) -> Path:
    arrays = {}
    for g, d in res.grippers.items():
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                arrays[f"gripper/{g}/{k}"] = v
    for g, d in res.joints.items():
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                arrays[f"joints/{g}/{k}"] = v
        arrays[f"joints/{g}/names"] = np.array(d["names"])
    arrays["meta"] = np.array(json.dumps({"fps": res.fps, "robot": res.robot, **res.meta}))
    np.savez_compressed(path, **arrays)
    return Path(path)


def human_video_to_demo(video: str | Path, out: str | Path, tracker: str | dict = "nanobanana3",
                        robot: str | dict = "aloha_gripper", task: str = "", tracker_overrides=None,
                        robot_overrides=None, fps: float | None = None, write_bundle: bool = True,
                        max_frames: int | None = None) -> Path:
    """Video of a human doing the task -> ``out/`` with rig.yaml, bundle/, track.npz, retarget.npz."""
    from rlcap.export.vlab import write_bundle as _bundle
    from rlcap.export.vlab import write_rig
    from rlcap.io_video import read_video

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames = None
    if isinstance(video, np.ndarray):
        frames = video
    elif Path(video).suffix.lower() != ".glb" and Path(video).exists():
        frames, vfps = read_video(video, 1, max_frames)
        fps = fps or vfps
    tr = make_tracker(tracker, tracker_overrides).track(frames if frames is not None and not _needs_path(tracker)
                                                        else video, fps)
    tr.save(out / "track.npz")
    res = make_retargeter(robot, robot_overrides)(tr)
    save_retarget(res, out / "retarget.npz")
    grippers = {}
    for g, d in res.grippers.items():
        grippers[g] = {"tcp_pose": d["tcp_pose"], "width": d["width"], "robot": res.robot}
    for g, d in res.joints.items():
        # dexterous hands: the wrist pose stands in for the TCP; the hand's joints ride along
        grippers[g] = {"tcp_pose": d["wrist_pose"], "width": np.full(len(d["q"]), np.nan), "joints": d["q"],
                       "robot": res.robot}
    cams = {}
    if frames is not None:
        Tw = np.asarray(res.meta["T_world_src"]) if tr.frame == "camera" else None
        cams["human_cam"] = {"frames": frames[: tr.T], "kind": "static", "K": tr.K, "T_world_cam": Tw}
    extra = {"tracker": tr.source, "retarget": res.robot, "hands": tr.hands}
    if res.joints:
        extra["joint_names"] = {g: d["names"] for g, d in res.joints.items()}
    rig_grippers = {g: {k: v for k, v in d.items() if k != "joints"} for g, d in grippers.items()
                    if np.isfinite(d["width"]).any()}
    if rig_grippers and cams:
        write_rig(out, fps=tr.fps, task=task, cameras=cams, grippers=rig_grippers,
                  world="rlcap: robot world from the human camera (frame.T_world_src)", extra=extra)
    if write_bundle and cams:
        _bundle(out / "bundle", fps=tr.fps, task=task, grippers=grippers, cameras=cams,
                source={"format": "rlcap-human", **extra})
    (out / "summary.json").write_text(json.dumps({
        "frames": tr.T, "fps": tr.fps, "tracker": tr.source, "robot": res.robot, "hands": tr.hands,
        "visible_frac": {s: float(tr.visible(s).mean()) for s in tr.hands},
        "dex_error_m": {g: float(np.nanmean(d["error_m"])) for g, d in res.joints.items()} or None,
    }, indent=1))
    return out


def _needs_path(tracker) -> bool:
    name = tracker if isinstance(tracker, str) else tracker.get("type", "")
    return "cartwheel" in name or "comic" in name      # Comic takes the original file (uploaded as is)


def aloha_episode_to_demo(episode: str | Path, out: str | Path, robot: str = "aloha", task: str | None = None,
                          cameras: dict | None = None) -> Path:
    """ALOHA HDF5 episode -> ``out/rig.yaml`` (+ frame folders) that vlab turns into a bundle by its own FK."""
    from rlcap.collect.episode import read_episode
    from rlcap.export.vlab import write_rig

    e = read_episode(episode)
    kinds = cameras or {"cam_high": {"kind": "static"}, "cam_low": {"kind": "static"},
                        "cam_left_wrist": {"kind": "wrist", "mount": "left"},
                        "cam_right_wrist": {"kind": "wrist", "mount": "right"}}
    cams = {c: {"frames": e["images"][c], **kinds.get(c, {"kind": "static"})} for c in e["camera_names"]}
    grippers = {"left": {"state": e["qpos"], "robot": robot, "arm": "left"},
                "right": {"state": e["qpos"], "robot": robot, "arm": "right"}}
    write_rig(out, fps=e["fps"], task=task if task is not None else e["task"], cameras=cams, grippers=grippers,
              world="aloha.xml world frame", extra={"source": str(episode)})
    return Path(out)


def collect(config: str | dict = "aloha", n: int = 1, seconds: float = 20.0, out: str | Path = "data/aloha",
            task: str = "", overrides=None) -> list[Path]:
    from rlcap.collect import FlashRecorder

    rec = FlashRecorder.from_config(config, overrides)
    try:
        return rec.record_session(n, seconds, out, task)
    finally:
        rec.close()
