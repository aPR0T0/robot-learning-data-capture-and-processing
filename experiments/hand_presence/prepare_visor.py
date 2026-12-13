"""Build egocentric hand / no-hand samples from EPIC-KITCHENS VISOR sparse annotations (CC BY-NC 4.0).

VISOR frames almost always show a hand, so besides the full frame each frame also gives:
  * a hand-free crop (label 0): a random crop that touches no (dilated) hand pixel
  * a hand crop (label 1)      : a crop of the same size range that holds a good part of a hand
so crop size or "kitchen view" cannot be used as a shortcut. Full frames with no hand at all are label 0, full
frames whose hands are tiny (< --min-area of the frame) are dropped.

    python prepare_visor.py --out ~/data/visor
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

REPO = "hk239/VISOR"
ROOT = "2v6cgv1x04ol22qp9rm9x2j6a7/GroundTruth-SparseAnnotations"
HAND = {"left hand", "right hand", "hand"}
W, H = 1920, 1080
MS = 4  # mask downscale


def hand_mask(anns) -> np.ndarray:
    m = np.zeros((H // MS, W // MS), np.uint8)
    for e in anns:
        if e["name"] in HAND:
            for seg in e["segments"]:
                if len(seg) >= 3:
                    cv2.fillPoly(m, [np.round(np.asarray(seg) / MS).astype(np.int32)], 1)
    return m


def rand_crop(rng, m, want_hand: bool, tries=40):
    mh, mw = m.shape
    dil = cv2.dilate(m, np.ones((9, 9), np.uint8)) if not want_hand else m
    total = m.sum()
    for _ in range(tries):
        h = int(mh * rng.uniform(0.45, 0.9))
        w = int(min(mw, h * rng.uniform(0.75, 1.8)))
        y, x = rng.randint(0, mh - h), rng.randint(0, mw - w)
        s = dil[y:y + h, x:x + w].sum()
        if (not want_hand and s == 0) or (want_hand and total and s >= max(0.5 * total, 0.01 * h * w)):
            return x * MS, y * MS, w * MS, h * MS
    return None


def save(im: Image.Image, path: Path, size: int):
    s = size / min(im.size)
    im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR).save(path, quality=92)


def process_video(args) -> list[tuple[str, int, str]]:
    split, part, vid, out, size, min_area = args
    rng = random.Random(vid)
    ann = json.load(open(hf_hub_download(REPO, f"{ROOT}/annotations/{split}/{vid}.json", repo_type="dataset")))
    zpath = hf_hub_download(REPO, f"{ROOT}/rgb_frames/{split}/{part}/{vid}.zip", repo_type="dataset")
    d = Path(out) / split
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(zpath) as z:
        names = {Path(n).name: n for n in z.namelist()}
        for fa in ann["video_annotations"]:
            n = fa["image"]["name"]
            if n not in names:
                continue
            m = hand_mask(fa["annotations"])
            frac = m.mean()
            im = Image.open(io.BytesIO(z.read(names[n]))).convert("RGB")
            if im.size != (W, H):
                im = im.resize((W, H))
            stem = n[:-4]
            if frac == 0 or frac >= min_area:
                save(im, d / f"{stem}_full.jpg", size)
                rows.append((f"{split}/{stem}_full.jpg", int(frac > 0), "full"))
            for want in (False, True):
                c = rand_crop(rng, m, want)
                if c:
                    x, y, w, h = c
                    tag = "crop1" if want else "crop0"
                    save(im.crop((x, y, x + w, y + h)), d / f"{stem}_{tag}.jpg", size)
                    rows.append((f"{split}/{stem}_{tag}.jpg", int(want), tag))
    Path(zpath).resolve().unlink()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/visor")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--min-area", type=float, default=0.002, help="min hand-pixel fraction for a full-frame positive")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    api = HfApi()
    for split in ("val", "train"):
        jobs = []
        for f in api.list_repo_tree(REPO, f"{ROOT}/rgb_frames/{split}", repo_type="dataset", recursive=True):
            if f.path.endswith(".zip"):
                part, vid = f.path.split("/")[-2], Path(f.path).stem
                jobs.append((split, part, vid, a.out, a.size, a.min_area))
        rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(process_video, jobs):
                rows += r
                print(f"[{split}] {len(rows)} samples", flush=True)
        with open(Path(a.out) / f"{split}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "hand", "kind"])
            w.writerows(rows)
        for k in ("full", "crop0", "crop1"):
            ys = [y for _, y, t in rows if t == k]
            print(f"{split} {k}: {len(ys)} ({sum(ys)} hand)", flush=True)


if __name__ == "__main__":
    main()
