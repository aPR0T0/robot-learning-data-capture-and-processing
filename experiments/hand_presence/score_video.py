"""Score the per-frame CSV from infer_video.py against a hand-labelled ground-truth JSON.

    python score_video.py --pred out/salad.csv --gt videos/salad_groundtruth.json
"""
from __future__ import annotations

import argparse
import csv
import json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    a = ap.parse_args()
    gt = json.load(open(a.gt))
    rows = {int(r["frame"]): r for r in csv.DictReader(open(a.pred))}
    res = {}
    for col in ("hand_detected", "raw"):
        ok, wrong = 0, []
        for idx, y in gt["labels"].items():
            r = rows[int(idx) * gt["frame_step"]]
            pred = int(r["hand_detected"]) if col == "hand_detected" else int(float(r["p_hand"]) >= 0.5)
            if pred == y:
                ok += 1
            else:
                wrong.append({"t_s": float(r["time_s"]), "label": y, "p_hand": float(r["p_hand"])})
        res["smoothed" if col == "hand_detected" else "raw"] = {
            "accuracy": ok / len(gt["labels"]), "correct": ok, "n": len(gt["labels"]), "errors": wrong}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
