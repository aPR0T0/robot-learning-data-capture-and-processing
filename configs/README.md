# configs

YAML with `_base_:` inheritance; every value can be overridden on the command line (`key.sub=value`).

- `collect/`: `aloha` (real ALOHA ports / IDs / cameras), `mock` (no hardware)
- `tracking/`: `comic46` / `cartwheel`, `nanobanana3` / `nanobanana`, `mediapipe`, `synthetic`
- `retarget/`: `aloha_gripper`, `umi_gripper`, `franka_hand`, `dex5`, `inspire_like`
- `robot_learning/`: pipelines to drop into robot-learning's `configs/pipeline/`
