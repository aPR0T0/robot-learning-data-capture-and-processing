# collect

ALOHA-style flash recording: leader arms drive the follower arms, and every tick logs follower state, leader action, effort and the newest frame from each camera.

| file | what |
|---|---|
| `recorder.py` | `FlashRecorder`: a deadline-scheduled 50 Hz loop, preallocated buffers, background JPEG + HDF5 saving, timing stats per episode (`episode_N.json`) |
| `hardware.py` | `DynamixelArm` (X-series over U2D2, protocol 2.0), `OpenCVCamera` (threaded, newest-frame), `MockArm` / `MockCamera` |
| `episode.py` | ALOHA HDF5 layout (`/observations/{qpos,qvel,effort,images/<cam>}`, `/action`, ALOHA 2 JPEG compression) read and write |

`rlcap collect --config mock` runs the whole thing with no hardware.
