import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from rlcap import api
from rlcap.cli import main
from rlcap.collect import FlashRecorder, read_episode, write_episode


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    out = tmp_path_factory.mktemp("eps")
    rec = FlashRecorder.from_config("mock")
    try:
        paths = rec.record_session(2, 1.0, out, task="stack cups")
    finally:
        rec.close()
    return paths


def test_recorder_rate_and_layout(episode):
    assert len(episode) == 2 and all(p.exists() for p in episode)
    stats = json.loads(episode[0].with_suffix(".json").read_text())
    assert stats["frames"] == 50 and stats["achieved_hz"] > 45, stats
    e = read_episode(episode[0])
    assert e["qpos"].shape == (50, 14) and e["action"].shape == (50, 14)
    assert set(e["images"]) == {"cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"}
    assert e["images"]["cam_high"].shape == (50, 240, 320, 3) and e["compress"]
    assert e["task"] == "stack cups" and e["fps"] == 50
    # follower tracks the leader (mock lag): action and qpos are close after the first frames
    assert np.abs(e["action"][10:] - e["qpos"][10:]).mean() < 0.1


def test_episode_roundtrip_uncompressed(tmp_path):
    T = 5
    data = {k: np.random.rand(T, 14) for k in ("qpos", "qvel", "effort", "action")}
    data["timestamps"] = np.arange(T) / 50
    data["images"] = {"cam": np.random.randint(0, 255, (T, 8, 8, 3), np.uint8)}
    p = write_episode(tmp_path / "e.hdf5", data, 50, "t", compress=False)
    e = read_episode(p)
    assert np.array_equal(e["images"]["cam"], data["images"]["cam"])
    assert np.allclose(e["qpos"], data["qpos"], atol=1e-6)


def test_aloha_episode_to_rig(episode, tmp_path):
    out = api.aloha_episode_to_demo(episode[0], tmp_path / "rig")
    spec = yaml.safe_load((out / "rig.yaml").read_text())
    assert spec["grippers"]["left"] == {"state": {"file": "left_state.npy"}, "robot": "aloha", "arm": "left"}
    assert spec["cameras"]["cam_left_wrist"] == {"kind": "wrist", "mount": "left", "frames": "frames/cam_left_wrist"}
    assert len(list((out / "frames" / "cam_high").glob("*.jpg"))) == 50
    assert np.load(out / "left_state.npy").shape == (50, 14)


def test_human_demo_end_to_end(tmp_path):
    from helpers import camera_hand_sequence, project
    from rlcap.io_video import default_K

    T, W, Hh = 24, 320, 240
    kp, _ = camera_hand_sequence(T, depth=0.5)
    K = default_K(W, Hh)
    uv = project(kp, K)
    n = {"i": 0}
    keys = list(range(0, T, 3)) + ([T - 1] if (T - 1) % 3 else [])

    def fake(jpeg, prompt):
        t = keys[n["i"]]
        n["i"] += 1
        pts = [[float(v / Hh * 1000), float(u / W * 1000)] for u, v in uv[t]]
        return json.dumps({"hands": [{"side": "right", "keypoints": pts,
                                      "z": ((kp[t, :, 2] - kp[t, 0, 2]) * 1000).tolist()}]})

    frames = np.full((T, Hh, W, 3), 90, np.uint8)
    tracker = {"type": "nanobanana", "call": fake, "concurrency": 1, "K": K.tolist(), "hands": ["right"]}
    out = api.human_video_to_demo(frames, tmp_path / "demo", tracker=tracker, robot="umi_gripper", task="pinch",
                                  fps=30)
    spec = yaml.safe_load((out / "rig.yaml").read_text())
    assert spec["grippers"]["main"]["pose"] == {"file": "main_tcp.npy", "rotation": "rotvec"}
    assert np.load(out / "main_tcp.npy").shape == (T, 6) and np.load(out / "main_width.npy").shape == (T, 1)
    meta = json.loads((out / "bundle" / "demo.json").read_text())
    assert meta["schema"] == "vlab-demo/2" and meta["primary"] == "main" and meta["views"]
    z = np.load(out / "bundle" / "trajectory.npz")
    assert z["tcp_pose__main"].shape == (T, 6) and z["T_world_cam__human_cam"].shape == (T, 4, 4)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["visible_frac"]["right"] > 0.9


def test_dex_demo_and_cli(tmp_path, capsys):
    assert main(["demo", "none.mp4", "--tracker", "synthetic", "--robot", "dex5", "--out", str(tmp_path / "d"),
                 "tracker.frames=20"]) == 0
    s = json.loads((tmp_path / "d" / "summary.json").read_text())
    assert s["robot"] == "dex5" and s["dex_error_m"]["right_hand"] < 0.01
    z = np.load(tmp_path / "d" / "retarget.npz")
    assert z["joints/right_hand/q"].shape[0] == 20
    assert main(["list"]) == 0
    assert "nanobanana3" in capsys.readouterr().out


# ------------------------------------------------------------------------------------- robot-learning itself
def _vlalab():
    root = os.environ.get("RLCAP_ROBOT_LEARNING", str(Path.home() / "robot-learning"))
    if Path(root, "src").exists() and str(Path(root, "src")) not in sys.path:
        sys.path.insert(0, str(Path(root, "src")))
    return pytest.importorskip("vlalab.demo.bundle")


def test_bundle_loads_in_vlalab(tmp_path):
    """Our numpy-only bundle loads through robot-learning's own loader (skipped when robot-learning is absent)."""
    B = _vlalab()
    from rlcap.export.vlab import write_bundle

    T = 40
    w = np.r_[np.full(10, 0.08), np.linspace(0.08, 0.02, 5), np.full(15, 0.02), np.linspace(0.02, 0.08, 5),
              np.full(5, 0.08)]
    pose = np.c_[np.linspace(0, 0.3, T)[:, None] * [1, 0, 0], np.zeros((T, 3))]
    out = write_bundle(tmp_path / "b", fps=30, task="t", grippers={"main": {"tcp_pose": pose, "width": w}},
                       cameras={"cam": {"frames": np.zeros((T, 32, 48, 3), np.uint8), "kind": "static"}},
                       source={"format": "rlcap-test"})
    b = B.load(out)
    assert b.grippers == ["main"] and b.tcp_pose().shape == (T, 6)
    assert b.events() is not None and b.active_arm() == "main"
    assert b.view_image(b.views[0]["id"]).shape == (32, 48, 3)


def test_rig_reads_in_vlalab_generic_reader(tmp_path):
    """robot-learning's data/generic_demo reader turns our rig.yaml into a bundle (skipped without robot-learning)."""
    _vlalab()
    generic = pytest.importorskip("vlalab.demo.readers.generic")
    from rlcap.export.vlab import write_rig

    T = 60
    w = np.r_[np.full(15, 0.08), np.linspace(0.08, 0.02, 5), np.full(20, 0.02), np.linspace(0.02, 0.08, 5),
              np.full(15, 0.08)]
    pose = np.c_[np.linspace(0, 0.3, T)[:, None] * [1, 0, 0], np.zeros((T, 3))]
    spec = write_rig(tmp_path / "rig", fps=30, task="move it",
                     cameras={"cam": {"frames": np.zeros((T, 32, 48, 3), np.uint8), "kind": "static"}},
                     grippers={"main": {"tcp_pose": pose, "width": w}})
    import inspect

    sig = inspect.signature(generic.read)
    kw = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
    b = generic.read(tmp_path / "bundle", spec, **{**kw})
    assert b.grippers == ["main"] and len(b.t) == T
    assert np.allclose(b.tcp_pose()[:, :3], pose[:, :3], atol=1e-6)
