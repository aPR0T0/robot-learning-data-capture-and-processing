import json

import numpy as np
import pytest

from helpers import camera_hand_sequence, hand_rig_glb, project
from rlcap.hand import model as H
from rlcap.io_video import default_K
from rlcap.retarget import make_retargeter
from rlcap.tracking import available, make_tracker
from rlcap.tracking.cartwheel import CartwheelError, CartwheelTracker
from rlcap.tracking.gltf_motion import Y_UP_TO_Z_UP, classify
from rlcap.tracking.lift import lift_to_camera
from rlcap.tracking.nanobanana import parse_response, resolve_model


def test_registry():
    assert {"cartwheel", "nanobanana", "mediapipe", "synthetic"} <= set(available())
    assert make_tracker("comic46").comic_model == "comic4.6"
    assert make_tracker("nanobanana3", stride=5).stride == 5


# ------------------------------------------------------------------------------------- 2D -> 3D lifting
def test_lift_recovers_depth():
    kp, _ = camera_hand_sequence(10, depth=0.6)
    K = default_K(1280, 720)
    uv = project(kp, K)
    rel = kp[..., 2] - kp[..., :1, 2]
    lifted = lift_to_camera(uv, K, rel)
    err = np.linalg.norm(lifted - kp, axis=-1)
    assert np.median(err) < 0.02, np.median(err)
    assert np.allclose(lifted[:, 0, 2], 0.6, rtol=0.1)


# ------------------------------------------------------------------------------------- Nano Banana 3
def test_parse_response_variants():
    kp = np.tile([[500, 250]], (21, 1)).tolist()
    txt = "```json\n" + json.dumps({"hands": [{"side": "Left", "keypoints": kp, "z": [0] * 21}]}) + "\n```"
    out = parse_response(txt, 1000, 800)
    assert len(out) == 1 and out[0]["side"] == "left"
    assert np.allclose(out[0]["uv"][0], [250, 400])
    assert parse_response("no hands here", 100, 100) == []
    assert parse_response('{"hands": [{"keypoints": [[1, 2]]}]}', 100, 100) == []


def test_model_alias(monkeypatch):
    assert resolve_model("nano-banana-pro") == "gemini-3-pro-image-preview"
    monkeypatch.setenv("RLCAP_NANOBANANA3_MODEL", "gemini-9-image")
    assert resolve_model("nano-banana-3") == "gemini-9-image"
    assert resolve_model("custom-id") == "custom-id"


def test_nanobanana_with_fake_model():
    """A fake Gemini that answers with the true projected keypoints: the tracker must interpolate the skipped
    frames, lift to 3D, and the gripper retargeter must see the pinch close and open."""
    T, W, Hh = 30, 640, 480
    kp, closure = camera_hand_sequence(T, depth=0.5)
    K = default_K(W, Hh)
    uv = project(kp, K)
    calls = []

    def fake_call(jpeg: bytes, prompt: str) -> str:
        i = len(calls)
        calls.append(prompt)
        t = keys[i]
        pts = [[float(v / Hh * 1000), float(u / W * 1000)] for u, v in uv[t]]
        z = ((kp[t, :, 2] - kp[t, 0, 2]) * 1000).tolist()
        return json.dumps({"hands": [{"side": "right", "keypoints": pts, "z": z, "confidence": 0.9}]})

    keys = list(range(0, T, 3)) + [T - 1]
    frames = np.zeros((T, Hh, W, 3), np.uint8)
    tr = make_tracker("nanobanana3", call=fake_call, concurrency=1, K=K.tolist(), hands=["right"]).track(frames, 30)
    assert len(calls) == len(keys) and "21 keypoints" in calls[0]
    assert tr.frame == "camera" and tr.keypoints.shape == (T, 1, 21, 3)
    err = np.linalg.norm(tr.hand("right") - kp, axis=-1)
    assert np.nanmedian(err) < 0.03
    res = make_retargeter("umi_gripper")(tr)
    c = res.grippers["main"]["closure"]
    assert np.corrcoef(c, closure)[0, 1] > 0.8


# ------------------------------------------------------------------------------------- Cartwheel Comic 4.6
def test_bone_name_classifier():
    assert classify("mixamorig:LeftHandIndex1") == ("left", "index", 1)
    assert classify("RightHand") == ("right", "wrist", None)
    assert classify("index_01_l") == ("left", "index", 1)
    assert classify("f_pinky.02.R") == ("right", "pinky", 2)
    assert classify("LeftForeArm")[1] is None


@pytest.mark.parametrize("nested", [True, False])
def test_glb_hand_motion(nested):
    kp_z, _ = camera_hand_sequence(12)
    kp_y = kp_z @ np.linalg.inv(Y_UP_TO_Z_UP).T            # write in glTF's Y-up
    glb = hand_rig_glb(kp_y, 30.0, "Right", nested)
    tr = CartwheelTracker(hands=["left", "right"], cache_dir=None).glb_to_track(glb, 30.0)
    assert tr.frame == "world" and tr.T == 12
    assert np.allclose(tr.hand("right"), kp_z, atol=1e-5)
    assert np.isnan(tr.hand("left")).all() and not tr.visible("left").any()


class FakeScenario:
    def __init__(self, glb_url, reject_first=True):
        self.glb_url, self.reject_first, self.runs = glb_url, reject_first, []

    def upload_video(self, path):
        return "asset_video"

    def run(self, model_id, params):
        self.runs.append(params)
        if self.reject_first and len(self.runs) == 1:
            raise CartwheelError("POST /generate -> HTTP 400: comicModel must be one of comic4, comic3")
        return "job_1"

    def wait(self, job_id, *a):
        return {"status": "success", "metadata": {"assetIds": ["asset_glb"]}}

    def asset_url(self, asset_id):
        return self.glb_url


def test_cartwheel_api_flow_with_fallback(tmp_path):
    kp_z, _ = camera_hand_sequence(8)
    glb = tmp_path / "out.glb"
    glb.write_bytes(hand_rig_glb(kp_z @ np.linalg.inv(Y_UP_TO_Z_UP).T, 30.0))
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake video")
    fake = FakeScenario(glb.resolve().as_uri())
    tracker = make_tracker("comic46", client=fake, cache_dir=str(tmp_path / "cache"), hands=["right"])
    tr = tracker.track(video)
    assert [r["comicModel"] for r in fake.runs] == ["comic4.6", "comic4"]
    assert fake.runs[0]["outputFormat"] == "glb" and fake.runs[0]["video"] == "asset_video"
    assert tr.meta["comic_model"] == "comic4" and np.allclose(tr.hand("right"), kp_z, atol=1e-5)
    # second call is served from the cache: no new runs
    tracker.track(video)
    assert len(fake.runs) == 2


def test_cartwheel_needs_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("SCENARIO_API_KEY", raising=False)
    v = tmp_path / "v.mp4"
    v.write_bytes(b"x")
    with pytest.raises(CartwheelError, match="SCENARIO_API_KEY"):
        make_tracker("cartwheel", cache_dir=None).track(v)


def test_synthetic_shapes():
    tr = make_tracker("synthetic", hands=["left", "right"], frames=10).track()
    assert tr.keypoints.shape == (10, 2, 21, 3) and np.isfinite(tr.keypoints).all()
    # bone lengths of the synthetic hand are the canonical ones
    kp = tr.hand("right")[0]
    L = np.array([np.linalg.norm(kp[c] - kp[p]) for p, c in H.BONES])
    assert np.allclose(L, H.bone_lengths(), atol=1e-9)
