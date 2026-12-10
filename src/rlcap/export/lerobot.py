"""ALOHA episodes -> a LeRobot dataset (``pip install rlcap[lerobot]``), the format robot-learning's
``data/lerobot_demo`` and LeRobot training read. Joint names follow LeRobot's ALOHA datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rlcap.collect.episode import read_episode

JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"]
NAMES = [f"{s}_{j}" for s in ("left", "right") for j in JOINTS]


def episodes_to_lerobot(episodes: list[str | Path], repo_id: str, root: str | Path, task: str | None = None,
                        use_videos: bool = True, push: bool = False) -> Path:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ModuleNotFoundError as e:                      # older lerobot layouts (< 0.3)
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        except ModuleNotFoundError:
            raise e from None

    first = read_episode(episodes[0])
    D = first["qpos"].shape[1]
    names = NAMES if D == 14 else [f"j{i}" for i in range(D)]
    features = {
        "observation.state": {"dtype": "float32", "shape": (D,), "names": names},
        "observation.velocity": {"dtype": "float32", "shape": (D,), "names": names},
        "observation.effort": {"dtype": "float32", "shape": (D,), "names": names},
        "action": {"dtype": "float32", "shape": (D,), "names": names},
    }
    for c, v in first["images"].items():
        features[f"observation.images.{c}"] = {"dtype": "video" if use_videos else "image",
                                               "shape": tuple(v.shape[1:]), "names": ["height", "width", "channel"]}
    ds = LeRobotDataset.create(repo_id, fps=int(round(first["fps"])), features=features, root=Path(root),
                               use_videos=use_videos)
    for p in episodes:
        e = read_episode(p)
        for i in range(len(e["action"])):
            frame = {"observation.state": e["qpos"][i].astype(np.float32),
                     "observation.velocity": e["qvel"][i].astype(np.float32),
                     "observation.effort": e["effort"][i].astype(np.float32),
                     "action": e["action"][i].astype(np.float32),
                     "task": task or e["task"] or "teleop"}
            for c, v in e["images"].items():
                frame[f"observation.images.{c}"] = v[i]
            ds.add_frame(frame)
        ds.save_episode()
    if hasattr(ds, "finalize"):
        ds.finalize()
    if push:
        ds.push_to_hub()
    return Path(root)
