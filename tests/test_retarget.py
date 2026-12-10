import textwrap

import numpy as np
import pytest

from rlcap.hand import model as H
from rlcap.retarget import HandModel, make_retargeter
from rlcap.tracking import HandTrack, make_tracker
from rlcap.tracking.synthetic import pick_place_motion


@pytest.fixture(scope="module")
def synth():
    return make_tracker("synthetic", frames=120).track()


def test_gripper_follows_pinch(synth):
    res = make_retargeter("umi_gripper")(synth)
    d = res.grippers["main"]
    assert d["tcp_pose"].shape == (120, 6) and d["width"].shape == (120,)
    _, closure = pick_place_motion(120, "right", 0)
    w = d["width"]
    assert w[:20].mean() > 0.06                       # open while reaching
    assert w[closure > 0.99].mean() < 0.02            # closed while carrying
    assert np.all((w >= 0) & (w <= 0.08))
    # TCP sits between the thumb and index tips
    kp = synth.hand("right")
    pinch = 0.5 * (kp[:, 4] + kp[:, 8])
    assert np.median(np.linalg.norm(d["tcp_pose"][:, :3] - pinch, axis=1)) < 0.01
    # approach axis (TCP z) is the palm's forward axis
    from rlcap.retarget.common import pose_to_mat

    z = pose_to_mat(d["tcp_pose"])[:, :3, 2]
    fwd = H.palm_frame(kp)[:, :3, 1]
    assert np.median((z * fwd).sum(-1)) > 0.95


def test_aloha_two_arms_and_state(synth):
    tr = make_tracker("synthetic", frames=60, hands=["left", "right"]).track()
    res = make_retargeter("aloha_gripper")(tr)
    assert set(res.grippers) == {"left", "right"}
    for d in res.grippers.values():
        assert d["state"].min() >= 0 and d["state"].max() <= 1
        assert np.all((d["width"] >= 0.004 - 1e-9) & (d["width"] <= 0.074 + 1e-9))


def test_gripper_camera_frame_transform():
    kp, _ = pick_place_motion(30)
    tr = HandTrack(kp[:, None], np.ones((30, 1, 21)), 30, ["right"], "camera")
    res = make_retargeter("umi_gripper", frame={"T_world_src": {"xyz": [1, 2, 3]}}, smoothing={"enabled": False})(tr)
    pinch = 0.5 * (kp[:, 4] + kp[:, 8]) + [1, 2, 3]
    assert np.median(np.linalg.norm(res.grippers["main"]["tcp_pose"][:, :3] - pinch, axis=1)) < 0.01


@pytest.mark.parametrize("name,tol", [("dex5", 0.003), ("inspire_like", 0.03)])
def test_dex_recovers_canonical_poses(name, tol):
    rt = make_retargeter(name, smoothing={"enabled": False})
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(4):
        kp = H.hand_fk(rng.uniform(0, 1.2, (5, 3)), rng.uniform(-0.2, 0.2))
        _, e = rt.solve(kp, rt.q0)
        errs.append(e)
    assert max(errs) < tol, errs


def test_dex_sequence_and_left_hand(synth):
    tr = make_tracker("synthetic", frames=30, hands=["left"]).track()
    res = make_retargeter("dex5", hands={"lh": "left"})(tr)
    d = res.joints["lh"]
    assert d["q"].shape == (30, len(d["names"])) and np.nanmax(d["error_m"]) < 0.01
    rt = make_retargeter("dex5")
    assert np.all(d["q"] >= rt.model.lo - 1e-9) and np.all(d["q"] <= rt.model.hi + 1e-9)


def test_mimic_joints_follow():
    m = HandModel([{"name": "a", "axis": [1, 0, 0], "limit": [0, 1]},
                   {"name": "b", "parent": "a", "xyz": [0, 0.05, 0], "axis": [1, 0, 0],
                    "mimic": {"joint": "a", "multiplier": 2.0, "offset": 0.1}}],
                  {"index_tip": {"joint": "b", "xyz": [0, 0.03, 0]}})
    assert m.active == ["a"]
    assert np.isclose(m.joint_values(np.array([0.3]))["b"], 0.7)


def test_urdf_hand(tmp_path):
    urdf = tmp_path / "hand.urdf"
    urdf.write_text(textwrap.dedent("""
        <robot name="toy">
          <link name="palm"/><link name="i1"/><link name="i2"/>
          <joint name="j1" type="revolute"><parent link="palm"/><child link="i1"/>
            <origin xyz="0.025 0.09 0" rpy="0 0 0"/><axis xyz="-1 0 0"/><limit lower="0" upper="1.6"/></joint>
          <joint name="j2" type="revolute"><parent link="i1"/><child link="i2"/>
            <origin xyz="0 0.045 0" rpy="0 0 0"/><axis xyz="-1 0 0"/><limit lower="0" upper="1.6"/>
            <mimic joint="j1" multiplier="1.0" offset="0"/></joint>
        </robot>"""))
    rt = make_retargeter({"type": "dex", "urdf": str(urdf), "hands": {"h": "right"},
                          "keypoints": {"index_mcp": {"link": "i1"}, "index_pip": {"link": "i2"},
                                        "index_tip": {"link": "i2", "xyz": [0, 0.047, 0]}},
                          "vectors": [["wrist", "index_tip", 1.0], ["index_mcp", "index_tip", 1.0]],
                          "smoothing": {"enabled": False}})
    assert rt.model.active == ["i1"]
    curl = np.zeros((5, 3))
    curl[1] = [0.5, 0.5, 0.0]
    kp = H.hand_fk(curl)
    q, e = rt.solve(kp, rt.q0)
    assert abs(q[0] - 0.5) < 0.05 and e < 0.005


def test_no_hand_video_gives_invalid_not_crash():
    """A track with no detections (all NaN) retargets to all-invalid frames instead of raising."""
    import numpy as np
    from rlcap.retarget import make_retargeter
    from rlcap.retarget.common import mat_to_pose, pose_to_mat
    from rlcap.tracking.schema import HandTrack

    kp = np.full((8, 2, 21, 3), np.nan)
    tr = HandTrack(kp, np.zeros((8, 2, 21)), 15.0, ["left", "right"], "camera", "mediapipe")
    res = make_retargeter("aloha_gripper")(tr)
    assert res.grippers
    for d in res.grippers.values():
        assert not np.asarray(d["valid"]).any()
    T = np.tile(np.eye(4), (3, 1, 1)); T[1] = np.nan
    P = mat_to_pose(T)
    assert np.isnan(P[1]).all() and np.allclose(P[[0, 2]], 0)
    assert np.isnan(pose_to_mat(P)[1, :3, :3]).all()
