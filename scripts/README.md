# scripts

- `aws_test.py`: runs the test suite on a throwaway, self-terminating EC2 instance (`uv run --with boto3 scripts/aws_test.py`)
- `gen_hand_configs.py`: regenerates `configs/retarget/dex5.yaml` and `inspire_like.yaml` from the canonical hand
