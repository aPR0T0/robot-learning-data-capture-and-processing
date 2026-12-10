#!/usr/bin/env bash
# pytest only (core install), with robot-learning integration when a checkout is given: scripts/quick_test.sh [RL_DIR]
set -u
cd "$(dirname "$0")/.."
uv venv --python 3.12 --clear .venv && . .venv/bin/activate && uv pip install -e '.[test]' || exit 1
[ -n "${1:-}" ] && export RLCAP_ROBOT_LEARNING="$1"
python -m pytest -rA -p no:cacheprovider tests/ && echo "STAGE pytest PASS" || { echo "STAGE pytest FAIL"; exit 1; }
