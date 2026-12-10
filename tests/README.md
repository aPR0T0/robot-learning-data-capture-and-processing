# tests

`uv run pytest`: CPU only, no API keys, no hardware (fake Gemini / Scenario backends, mock arms and cameras, synthetic GLBs). The two robot-learning integration tests run when `RLCAP_ROBOT_LEARNING` (default `~/robot-learning`) is present, and skip otherwise.
