"""Build a hand-in-frame / no-hand image dataset from COCO-WholeBody.

COCO-WholeBody (Jin et al., ECCV 2020) adds left/right hand boxes to every annotated person in COCO 2017.
Here an image counts as:
  * hand (1)    : at least one valid hand box whose shorter side is >= --min-hand px (original resolution)
  * no hand (0) : no valid hand box at all and no person missing keypoints (no unannotated people)
  * ambiguous   : only tiny hands, or people whose hands were never annotated -> dropped

Images are resized to a short side of --size px and written as JPEG along with a labels CSV per split.

    python prepare.py --out /data/hands --train-shards 20
"""
from __future__ import annotations

import argparse
import csv
import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "harsh-7070/COCO-Wholebody-annotated"
N_TRAIN_SHARDS = 42


def label_of(objs: dict, min_hand: float) -> int | None:
    hands = []
    for side in ("lefthand", "righthand"):
        for valid, box in zip(objs[f"{side}_valid"] or [], objs[f"{side}_box"] or []):
            if valid:
                hands.append(min(box[2], box[3]))
    if any(s >= min_hand for s in hands):
        return 1
    if hands:
        return None  # only tiny hands: ambiguous
    # People with no keypoints (crowds, tiny people) never got hand annotations, so their hands may be visible.
    for nk, crowd in zip(objs["num_keypoints"] or [], objs["iscrowd"] or []):
        if crowd or nk == 0:
            return None
    return 0


def process_shard(args) -> list[tuple[str, int]]:
    shard, split, out, size, min_hand = args
    path = hf_hub_download(REPO, shard, repo_type="dataset")
    img_dir = Path(out) / split
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=64, columns=["image", "image_id", "objects"]):
        for rec in batch.to_pylist():
            y = label_of(rec["objects"], min_hand)
            if y is None:
                continue
            name = f"{rec['image_id']:012d}.jpg"
            im = Image.open(io.BytesIO(rec["image"]["bytes"])).convert("RGB")
            s = size / min(im.size)
            im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
            im.save(img_dir / name, quality=92)
            rows.append((f"{split}/{name}", y))
    os.remove(os.path.realpath(path))  # keep the disk small
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/hands")
    ap.add_argument("--train-shards", type=int, default=20, help="how many of the 42 train shards to use")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--min-hand", type=float, default=16.0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    jobs = {"val": [("data/validation-00000-of-00002.parquet", "val"), ("data/validation-00001-of-00002.parquet", "val")]}
    jobs["train"] = [(f"data/train-{i:05d}-of-{N_TRAIN_SHARDS:05d}.parquet", "train") for i in range(a.train_shards)]
    for split, shards in jobs.items():
        rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(process_shard, [(s, sp, a.out, a.size, a.min_hand) for s, sp in shards]):
                rows += r
                print(f"[{split}] {len(rows)} images", flush=True)
        with open(Path(a.out) / f"{split}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "hand"])
            w.writerows(rows)
        pos = sum(y for _, y in rows)
        print(f"{split}: {len(rows)} images, {pos} hand / {len(rows) - pos} no-hand", flush=True)


if __name__ == "__main__":
    main()
