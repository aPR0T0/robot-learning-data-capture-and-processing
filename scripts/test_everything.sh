#!/usr/bin/env bash
# Every check this repo has, stage by stage, on a fresh Linux machine (what scripts/aws_test.py runs on EC2).
#   scripts/test_everything.sh [ROBOT_LEARNING_DIR]
# Prints "STAGE <name> PASS|FAIL|SKIP" lines and a summary; exits non-zero if any stage failed.
# Needs: uv on PATH, python 3.12 available to uv, internet for package installs.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RL="${1:-${RLCAP_ROBOT_LEARNING:-}}"
WORK="${RLCAP_TEST_WORK:-$(mktemp -d)}"
LOGS="$WORK/logs"
mkdir -p "$LOGS"
cd "$ROOT"
declare -a RESULTS=()
FAILED=0

stage() {   # stage NAME CMD...
  local name="$1"; shift
  local t0=$SECONDS
  if "$@" > "$LOGS/$name.log" 2>&1; then
    RESULTS+=("STAGE $name PASS ($((SECONDS - t0))s)")
  else
    RESULTS+=("STAGE $name FAIL ($((SECONDS - t0))s)")
    FAILED=1
    echo "---- $name (last 40 lines) ----"
    tail -40 "$LOGS/$name.log"
  fi
  echo "${RESULTS[-1]}"
}

# ------------------------------------------------------------------ 0. system libraries (OpenCV needs libGL; MediaPipe Tasks needs libEGL/GLES)
if ! { ldconfig -p 2>/dev/null | grep -q libGL.so.1 && ldconfig -p | grep -q libEGL.so.1; }; then
  stage apt_gl_libs bash -c "sudo -n apt-get update -qq && sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libgl1 libglib2.0-0 libegl1 libgles2"
fi

# ------------------------------------------------------------------ 1. core install + unit tests
stage install_core bash -c "uv venv --python 3.12 --clear .venv && . .venv/bin/activate && uv pip install -e '.[test]'"
. .venv/bin/activate
stage pytest_core python -m pytest -rA -p no:cacheprovider tests/

# ------------------------------------------------------------------ 2. robot-learning integration
if [ -n "$RL" ] && [ -d "$RL/src/vlalab/demo" ]; then
  export RLCAP_ROBOT_LEARNING="$RL"
  stage pytest_robot_learning bash -c "python -m pytest -rA -p no:cacheprovider tests/test_collect_export.py -k vlalab \
      | tee /dev/stderr | grep -q '2 passed'"
else
  RESULTS+=("STAGE pytest_robot_learning SKIP (no robot-learning checkout with src/vlalab/demo)")
  echo "${RESULTS[-1]}"
fi

# ------------------------------------------------------------------ 3. every optional extra
stage install_all uv pip install -e '.[all,test]'
stage imports_all python - <<'EOF'
import cv2, dynamixel_sdk, h5py, mediapipe as mp
from google import genai
from google.genai import types
print("cv2", cv2.__version__, "mediapipe", mp.__version__, "genai", genai.__version__)
from rlcap.tracking import available
assert {"cartwheel", "nanobanana", "mediapipe", "synthetic"} <= set(available()), available()
EOF
stage video_io_opencv python - <<'EOF'
import numpy as np, tempfile, pathlib
from rlcap.io_video import read_video, write_video
d = pathlib.Path(tempfile.mkdtemp())
f = np.random.randint(0, 255, (20, 120, 160, 3), np.uint8)
p = write_video(d / "v.mp4", f, 25)
g, fps = read_video(p)
assert g.shape == f.shape and abs(fps - 25) < 0.5, (g.shape, fps)
g2, _ = read_video(p, stride=2)
assert len(g2) == 10
print("ok", g.shape, fps)
EOF
stage mediapipe_tracker python - <<'EOF'
# a real MediaPipe run end to end: a rendered hand-free video gives an all-NaN track (no crash, right shapes),
# then the demo pipeline still writes its summary
import numpy as np, tempfile, pathlib, json
from rlcap.io_video import write_video
from rlcap.tracking import make_tracker
from rlcap import api
d = pathlib.Path(tempfile.mkdtemp())
frames = np.full((15, 240, 320, 3), 200, np.uint8)
v = write_video(d / "empty.mp4", frames, 15)
tr = make_tracker("mediapipe").track(v)
assert tr.keypoints.shape == (15, 2, 21, 3) and tr.frame == "camera", tr.keypoints.shape
assert not tr.visible("right").any()
out = api.human_video_to_demo(v, d / "demo", tracker="mediapipe", robot="aloha_gripper")
print(json.loads((out / "summary.json").read_text()))
# real detection: MediaPipe's public two-hands sample photo held still for 10 frames
import urllib.request, io
from PIL import Image
url = "https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg"
img = np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=30).read())).convert("RGB"))
tr = make_tracker("mediapipe").track(np.repeat(img[None], 10, 0), 10)
vis = {s: int(tr.visible(s).sum()) for s in tr.hands}
print("hands visible per side over 10 frames:", vis, flush=True)
assert sum(vis.values()) >= 10, vis
k = tr.keypoints[~np.isnan(tr.keypoints).any(-1)]
assert np.all(k[:, 2] > 0) and np.all(k[:, 2] < 5), "lifted depth outside 0-5 m"
print("lifted depth range m:", float(k[:, 2].min()), float(k[:, 2].max()))
EOF
stage nanobanana_client_build python - <<'EOF'
# the real google-genai client path up to the network call: missing key is reported clearly
import os, numpy as np
os.environ.pop("GEMINI_API_KEY", None); os.environ.pop("GOOGLE_API_KEY", None)
from rlcap.tracking import make_tracker
t = make_tracker("nanobanana3", hands=["right"], concurrency=1)
try:
    t.track(np.zeros((1, 64, 64, 3), np.uint8), 30)
    raise SystemExit("expected a missing-key error")
except RuntimeError as e:
    assert "GEMINI_API_KEY" in str(e), e
    print("ok:", e)
EOF

# ------------------------------------------------------------------ 4. CLI, every subcommand
CLI="$WORK/cli"
mkdir -p "$CLI"
stage cli_list bash -c "rlcap list | grep -q nanobanana3 && rlcap list | grep -q 'tracker types'"
stage cli_collect_mock bash -c "rlcap collect --config mock --episodes 2 --seconds 2 --out $CLI/eps --task 'stack cups' \
    && test -f $CLI/eps/episode_0.hdf5 && test -f $CLI/eps/episode_1.hdf5 \
    && python -c \"import json; s=json.load(open('$CLI/eps/episode_1.json')); print(s); assert s['frames']==100 and s['achieved_hz']>45\""
stage cli_aloha2vlab bash -c "rlcap aloha2vlab $CLI/eps/episode_0.hdf5 --out $CLI/ep0 && test -f $CLI/ep0/rig.yaml \
    && test \$(ls $CLI/ep0/frames/cam_high | wc -l) -eq 100"
stage cli_track_retarget bash -c "rlcap track none.mp4 --tracker synthetic --out $CLI/t.npz frames=40 hands=[left,right] \
    && rlcap retarget $CLI/t.npz --robot aloha_gripper --out $CLI/r_aloha.npz \
    && rlcap retarget $CLI/t.npz --robot inspire_like --out $CLI/r_insp.npz 'hands={rh: right}' \
    && python -c \"import numpy as np; z=np.load('$CLI/r_aloha.npz'); assert z['gripper/left/tcp_pose'].shape==(40,6); \
z=np.load('$CLI/r_insp.npz'); assert z['joints/rh/q'].shape==(40,6); print('ok')\""
stage cli_demo_all_robots bash -c "for r in aloha_gripper umi_gripper franka_hand dex5 inspire_like; do \
    rlcap demo none.mp4 --tracker synthetic --robot \$r --out $CLI/demo_\$r tracker.frames=30 tracker.hands=[left,right] || exit 1; done"
stage cli_demo_video_bundle python - <<EOF
# a real video file through the demo pipeline (tracker fed by the file's frames) -> rig.yaml + bundle
import json, subprocess, numpy as np, pathlib, yaml, sys
sys.path.insert(0, "tests")
from helpers import camera_hand_sequence, project
from rlcap.io_video import write_video, default_K
from rlcap import api
T, W, H = 24, 320, 240
kp, _ = camera_hand_sequence(T)
K = default_K(W, H)
uv = project(kp, K)
v = write_video(pathlib.Path("$CLI") / "hand.mp4", np.full((T, H, W, 3), 120, np.uint8), 30)
keys = list(range(0, T, 3)) + [T - 1]
n = {"i": 0}
def fake(jpeg, prompt):
    t = keys[n["i"]]; n["i"] += 1
    return json.dumps({"hands": [{"side": "right", "keypoints": [[float(b / H * 1000), float(a / W * 1000)] for a, b in uv[t]],
                                  "z": ((kp[t, :, 2] - kp[t, 0, 2]) * 1000).tolist()}]})
out = api.human_video_to_demo(v, "$CLI/video_demo", tracker={"type": "nanobanana", "call": fake, "concurrency": 1,
                              "K": K.tolist(), "hands": ["right"]}, robot="umi_gripper", task="pinch")
spec = yaml.safe_load((out / "rig.yaml").read_text())
assert spec["cameras"]["human_cam"]["frames"] == "frames/human_cam" and (out / "bundle" / "demo.json").exists()
print(json.loads((out / "summary.json").read_text()))
EOF

# ------------------------------------------------------------------ 5. robot-learning reads what the CLI wrote
if [ -n "$RL" ] && [ -d "$RL/src/vlalab/demo" ]; then
  stage robot_learning_reads_cli_output python - <<EOF
import sys, inspect, numpy as np
sys.path.insert(0, "$RL/src")
from vlalab.demo import bundle as B
from vlalab.demo.readers import generic
b = B.load("$CLI/video_demo/bundle")
print("bundle:", b.grippers, b.tcp_pose().shape, len(b.views), "views")
sig = inspect.signature(generic.read)
kw = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
g = generic.read("$CLI/video_demo/vlab_bundle", "$CLI/video_demo/rig.yaml", **kw)
assert np.allclose(g.tcp_pose()[:, :3], b.tcp_pose()[:, :3], atol=1e-6)
print("generic_demo reader:", g.grippers, len(g.t), "frames,", len(g.views), "views")
EOF
fi

# ------------------------------------------------------------------ 6. LeRobot export (heavy: installs lerobot + torch)
stage install_lerobot uv pip install -e '.[lerobot]'
stage lerobot_export bash -c "rlcap lerobot $CLI/eps --repo-id local/rlcap_mock --root $CLI/lerobot_ds --task 'stack cups' \
    && python -c \"
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset('local/rlcap_mock', root='$CLI/lerobot_ds')
print(ds.num_episodes, 'episodes', ds.num_frames, 'frames', list(ds.features)[:6])
assert ds.num_episodes == 2 and ds.num_frames == 200
x = ds[0]; print({k: tuple(getattr(v, 'shape', ())) for k, v in x.items() if hasattr(v, 'shape')})
\""

echo
echo "================ SUMMARY ================"
printf '%s\n' "${RESULTS[@]}"
echo "logs: $LOGS"
exit $FAILED
