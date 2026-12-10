import numpy as np
import pytest

from rlcap import config as C
from rlcap.hand import model as H
from rlcap.retarget.common import OneEuro, mat_to_pose, pose_to_mat
from rlcap.tracking.schema import HandTrack, interpolate_gaps


def test_config_base_and_overrides():
    cfg = C.load("comic46", "tracking", ["frame_rate=60", "extra_params.moveInPlace=true"])
    assert cfg["type"] == "cartwheel" and cfg["comic_model"] == "comic4.6"
    assert cfg["frame_rate"] == 60 and cfg["extra_params"] == {"moveInPlace": True}
    mock = C.load("mock", "collect")
    assert mock["fps"] == 50 and mock["arms"]["left"]["leader"]["type"] == "mock"
    with pytest.raises(FileNotFoundError):
        C.load("does_not_exist", "tracking")


def test_hand_model_geometry():
    kp = H.hand_fk(np.zeros((5, 3)))
    L = H.bone_lengths()
    assert L.shape == (20,) and np.all(L > 0.01)
    P = H.palm_frame(kp)
    R = P[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(P[:3, 3], 0)
    # left hand is a mirror: same palm frame convention, fingers flex towards -z in both
    kl = H.hand_fk(0.8, side="left")
    Pl = H.palm_frame(kl, "left")
    assert np.isclose(np.linalg.det(Pl[:3, :3]), 1)
    tip_l = np.linalg.inv(Pl) @ np.r_[kl[8], 1]
    tip_r = np.linalg.inv(H.palm_frame(H.hand_fk(0.8))) @ np.r_[H.hand_fk(0.8)[8], 1]
    assert np.allclose(tip_l[[1, 2]], tip_r[[1, 2]], atol=1e-9) and np.isclose(tip_l[0], -tip_r[0])
    assert tip_r[2] < 0                     # curled fingers go to the palm side


def test_pose_roundtrip_and_filter():
    rng = np.random.default_rng(0)
    p = np.c_[rng.normal(size=(10, 3)), rng.uniform(-1, 1, (10, 3))]
    assert np.allclose(mat_to_pose(pose_to_mat(p)), p, atol=1e-9)
    f = OneEuro(30, 1.0, 0.0)
    noisy = 1.0 + rng.normal(0, 0.05, 300)
    out = np.array([f(np.array([x]))[0] for x in noisy])
    assert out[100:].std() < noisy[100:].std() * 0.5


def test_track_save_load_and_gaps(tmp_path):
    kp = np.random.default_rng(0).normal(size=(20, 2, 21, 3))
    kp[5:8, 0] = np.nan
    tr = HandTrack(kp, np.ones((20, 2, 21)), 30.0, ["left", "right"], "world", "x", np.eye(3), (640, 480))
    tr2 = HandTrack.load(tr.save(tmp_path / "t.npz"))
    assert tr2.hands == ["left", "right"] and tr2.image_size == (640, 480) and np.allclose(tr2.K, np.eye(3))
    assert np.array_equal(np.isnan(tr2.keypoints), np.isnan(kp))
    assert not tr2.visible("left")[6] and tr2.visible("right").all()
    filled = interpolate_gaps(tr2.hand("left"), max_gap=5)
    assert np.isfinite(filled).all()
    assert np.isnan(interpolate_gaps(tr2.hand("left"), max_gap=2)[6]).all()
    with pytest.raises(ValueError):
        HandTrack(kp, np.ones((20, 2, 21)), 30.0, ["right"])
