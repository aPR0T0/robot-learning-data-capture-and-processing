# robot-learning-data-capture-and-processing (`rlcap`)

Data for robot learning, from two sources, in one format that [robot-learning](https://github.com/aPR0T0/robot-learning) (`vlab`) reads:

1. **Flash ALOHA collection**: bimanual leader → follower teleop recorded at 50 Hz to ALOHA HDF5 episodes. Cameras run on their own threads, the loop is deadline-scheduled, and saving happens in the background ([src/rlcap/collect](src/rlcap/collect/README.md)).
2. **Human hand + finger tracking**: a video of a person doing the task becomes 21-keypoint hand tracks. Trackers: **Cartwheel Comic 4.6**, **Nano Banana 3** (Gemini), MediaPipe, or a synthetic hand ([src/rlcap/tracking](src/rlcap/tracking/README.md)).
3. **Retargeting**: hand tracks become robot actions. Parallel grippers (ALOHA, UMI, Franka) get TCP pose + jaw width. Dexterous hands (any URDF, or the bundled 20-DoF `dex5` and 6-DoF `inspire_like`) get joint angles through vector retargeting ([src/rlcap/retarget](src/rlcap/retarget/README.md)).
4. **robot-learning integration**: each demo folder holds a `rig.yaml` for vlab's `data/generic_demo` and a ready `vlab-demo/2` bundle ([src/rlcap/export](src/rlcap/export/README.md)).

```
video ──tracker──▶ HandTrack (T, H, 21, 3) ──retargeter──▶ TCP poses + widths | hand joints ──▶ rig.yaml + bundle/ ──▶ vlab
ALOHA leaders ──flash recorder──▶ episode_N.hdf5 ─────────────────────────────────────────────▶ rig.yaml (vlab FK) ──▶ vlab
```

## Install (one uv command)

```bash
git clone <this repo> && cd robot-learning-data-capture-and-processing
uv sync --extra test                     # core + tests; add --extra all for hardware, Gemini, MediaPipe, OpenCV
uv run pytest                            # 30 tests, ~10 s, CPU only, no keys, no hardware
```

Extras: `aloha` (h5py, OpenCV, dynamixel-sdk), `nanobanana` (google-genai), `mediapipe`, `video`, `lerobot`, `all`.

## Use it: the CLI

```bash
# 1. ALOHA teleop: 50 episodes of 20 s (configs/collect/aloha.yaml; `--config mock` runs with no hardware)
uv run rlcap collect --config aloha --episodes 50 --seconds 20 --out data/cups --task "put the cup on the plate"

# 2+3. A human video becomes a robot demo: track the hands, retarget, export
uv run rlcap demo pick.mp4 --tracker comic46     --robot aloha_gripper --out runs/pick --task "pick the cup"
uv run rlcap demo pick.mp4 --tracker nanobanana3 --robot dex5          --out runs/pick_dex
uv run rlcap demo pick.mp4 --tracker mediapipe   --robot umi_gripper   --out runs/pick_umi

# the steps one at a time; any config value can be overridden with key=value
uv run rlcap track pick.mp4 --tracker nanobanana3 --out runs/pick/track.npz stride=2 model=gemini-3-pro-image-preview
uv run rlcap retarget runs/pick/track.npz --robot inspire_like --out runs/pick/retarget.npz scale=1.1

# 4. into robot-learning
uv run rlcap aloha2vlab data/cups/episode_0.hdf5 --out runs/ep0
uv run rlcap lerobot data/cups --repo-id me/aloha_cups --root datasets/aloha_cups
uv run rlcap list                        # every config and tracker
```

## Use it from robot-learning: a few arguments

From robot-learning's side, it's one `vlab` argument:

```bash
vlab run demo_real2sim demo.impl=data/generic_demo demo.spec=/abs/path/runs/pick/rig.yaml
```

Or copy [configs/robot_learning/demo_human_hand.yaml](configs/robot_learning/demo_human_hand.yaml) into robot-learning's `configs/pipeline/`. From Python (`uv add` this repo, or `pip install -e`):

```python
from rlcap import api
api.human_video_to_demo("pick.mp4", "runs/pick", tracker="comic46", robot="aloha_gripper", task="pick the cup")
api.aloha_episode_to_demo("data/cups/episode_0.hdf5", "runs/ep0")
api.collect("aloha", n=10, seconds=20, out="data/cups", task="put the cup on the plate")
```

`tests/test_collect_export.py` checks both outputs against robot-learning's own code. `vlalab.demo.bundle.load` must load the bundle, and `vlalab.demo.readers.generic.read` must turn the rig into a bundle. Set `RLCAP_ROBOT_LEARNING` to point at a checkout (default `~/robot-learning`).

## Trackers and keys

| tracker config | model | needs | output |
|---|---|---|---|
| `comic46` / `cartwheel` | Cartwheel Comic 4.6 through Scenario's API (`model_cartwheel-video-to-motion`). It falls back to `comic4` while the API doesn't list 4.6 yet | `SCENARIO_API_KEY`, `SCENARIO_API_SECRET`, `SCENARIO_PROJECT_ID` | world frame, metric, both hands from the GLB skeleton. A `.glb` from Cartwheel's web app works directly |
| `nanobanana3` | Nano Banana 3 (Gemini image model) prompted for 21 keypoints per hand on keyframes | `GEMINI_API_KEY` (or Vertex: `vertexai=true project=...`) | camera frame, lifted to metric with a hand-size prior |
| `mediapipe` | MediaPipe Hands, local | `--extra mediapipe` | camera frame, lifted |
| `synthetic` | parametric pick-and-place hand | nothing | world frame |

`nano-banana-3` resolves to `$RLCAP_NANOBANANA3_MODEL` if set. Otherwise it uses the newest Nano Banana id the code knows (`gemini-3-pro-image-preview`). Point it at a new model id with `model=<id>`, no code change needed.

## Hand-visible pre-check

Before tracking, check that a hand is visible at all. This uses a 2.5 M-param MobileNetV4 classifier that runs at
about 45 FPS on a CPU. See [experiments/hand_presence](experiments/hand_presence/README.md).

```python
from detector import HandPresence  # experiments/hand_presence
visible, p = HandPresence().is_hand(frame_rgb)
```

## Tests on AWS

```bash
aws login                                 # or: aws configure sso   (any boto3 credential source works)
uv run --with boto3 scripts/aws_test.py   # throwaway c7i.large, tests + robot-learning integration, self-terminating
```

[scripts/aws_test.py](scripts/aws_test.py) needs no SSH, no open ports and no instance role. It uploads the repo to a private S3 bucket (`rlcap-ci-<account>-<region>`, objects expire after 7 days) and runs pytest on Ubuntu 24.04. It then prints the log and exits with pytest's exit code. The instance powers off and terminates itself when done, and after `--max-minutes` regardless.

## Layout

| folder | what |
|---|---|
| [src/rlcap/collect](src/rlcap/collect/README.md) | flash recorder, Dynamixel arms, OpenCV cameras, mock twins, ALOHA HDF5 I/O |
| [src/rlcap/tracking](src/rlcap/tracking/README.md) | `HandTrack`, the trackers, glTF skeleton reader, 2D → 3D lifting |
| [src/rlcap/retarget](src/rlcap/retarget/README.md) | gripper and dexterous-hand retargeters (YAML or URDF hands) |
| [src/rlcap/export](src/rlcap/export/README.md) | vlab rig + `vlab-demo/2` bundle, LeRobot datasets |
| [configs](configs/README.md) | `collect/`, `tracking/`, `retarget/`, `robot_learning/` |
| [scripts](scripts/README.md) | AWS test runner, hand config generator |
| [experiments/hand_presence](experiments/hand_presence/README.md) | hand-in-frame pre-check: MobileNetV4-Conv-Small checkpoint (97.6 % on first-person video, ~45 FPS on CPU) |
| [experiments/video_anonymizer](experiments/video_anonymizer/README.md) | hides faces, phones, QR codes, cards, phone numbers and plates; hands and machine displays stay visible ([flowchart](experiments/video_anonymizer/flowchart/flowchart.png)) |
| [tests](tests/README.md) | CPU test suite |

## References

1. T. Z. Zhao, V. Kumar, S. Levine, C. Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ALOHA / ACT). RSS 2023.
2. ALOHA 2 Team. *ALOHA 2: An Enhanced Low-Cost Hardware for Bimanual Teleoperation*. 2024. https://aloha-2.github.io
3. Y. Qin et al. *AnyTeleop: A General Vision-Based Dexterous Robot Arm-Hand Teleoperation System*. RSS 2023 (vector retargeting, as in dex-retargeting).
4. G. Casiez, N. Roussel, D. Vogel. *1€ Filter: A Simple Speed-Based Low-Pass Filter for Noisy Input in Interactive Systems*. CHI 2012.
5. Cartwheel, *Comic* motion-capture models. https://getcartwheel.com/model/comic. Scenario API: https://docs.scenario.com
6. Google, *Nano Banana Pro (Gemini 3 Pro Image)*. https://blog.google/technology/developers/gemini-3-pro-image-developers/
7. F. Zhang et al. *MediaPipe Hands: On-device Real-time Hand Tracking*. 2020. arXiv:2006.10214
