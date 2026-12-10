# tracking

Video → `HandTrack`: keypoints `(T, H, 21, 3)` in MANO / MediaPipe order, confidence, fps, and the frame (`camera`, `world` or `image`).

| file | what |
|---|---|
| `cartwheel.py` | Cartwheel Comic 4.6 via Scenario's API. Uploads the video, runs the model (falls back to `comic4`), downloads the GLB, reads the hand bones. Results are cached by video hash |
| `gltf_motion.py` | numpy glTF 2.0 reader: samples the animation, runs FK over the node tree, and maps bone names (Mixamo / Unreal / Blender) to the 21 keypoints |
| `nanobanana.py` | Nano Banana 3 (Gemini) prompted for 21 keypoints + relative depth per hand on keyframes, interpolated and lifted |
| `mediapipe_tracker.py` | local MediaPipe Hands |
| `synthetic.py` | parametric pick-and-place hand |
| `lift.py` | 2D → metric 3D from the palm size and canonical bone lengths |
| `schema.py` | `HandTrack` (save / load `.npz`), gap interpolation |
