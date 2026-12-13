"""Run the hand-in-frame classifier on every frame of a video and write an annotated MP4.

Each frame gets a banner with the hand probability and the decision (HAND DETECTED / NO HAND), plus a timeline
of the probability along the bottom. The banner number, the decision and the timeline all use the same
median-smoothed probability, so they always agree. A per-frame CSV (raw + smoothed) is written next to the video.

    python infer_video.py --video in.mp4 --out out.mp4 [--ckpt checkpoints/mnv4s_hand_v2.pt] [--device cpu]
"""
from __future__ import annotations

import argparse
import csv

import cv2
import imageio.v2 as iio
import numpy as np

from detector import DEFAULT_CKPT, HandPresence, median_smooth


def draw(frame, p, hand, hist, i, n, scale):
    h, w = frame.shape[:2]
    out = frame.copy()
    col = (40, 200, 60) if hand else (220, 50, 50)  # RGB
    bh = int(70 * scale)
    cv2.rectangle(out, (0, 0), (w, bh), (0, 0, 0), -1)
    out[:bh] = (0.35 * frame[:bh] + 0.65 * out[:bh]).astype(np.uint8)
    cv2.rectangle(out, (0, 0), (int(12 * scale), bh), col, -1)
    txt = "HAND DETECTED" if hand else "NO HAND"
    fs, th = 1.4 * scale, max(2, int(3 * scale))
    cv2.putText(out, txt, (int(28 * scale), int(48 * scale)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
    num = f"p(hand) = {p:.2f}"
    (tw, _), _ = cv2.getTextSize(num, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    cv2.putText(out, num, (w - tw - int(24 * scale), int(48 * scale)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (255, 255, 255), th, cv2.LINE_AA)
    # timeline: probability of every frame so far, threshold line at 0.5, playhead
    gh, y0 = int(60 * scale), h - int(60 * scale) - int(10 * scale)
    band = out[y0:y0 + gh]
    out[y0:y0 + gh] = (0.4 * band).astype(np.uint8)
    xs = (np.arange(len(hist)) * (w - 1) / max(n - 1, 1)).astype(int)
    ys = (y0 + gh - 1 - np.asarray(hist) * (gh - 1)).astype(int)
    for k in range(1, len(xs)):
        c = (40, 200, 60) if hist[k] >= 0.5 else (220, 50, 50)
        cv2.line(out, (xs[k - 1], ys[k - 1]), (xs[k], ys[k]), c, max(1, int(2 * scale)), cv2.LINE_AA)
    ym = y0 + gh // 2
    for x in range(0, w, int(16 * scale)):
        cv2.line(out, (x, ym), (x + int(8 * scale), ym), (160, 160, 160), 1)
    px = int(i * (w - 1) / max(n - 1, 1))
    cv2.line(out, (px, y0), (px, y0 + gh), (255, 255, 255), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--smooth", type=int, default=5, help="median filter (frames) on the decision; 1 = off")
    ap.add_argument("--max-width", type=int, default=1280)
    a = ap.parse_args()
    det = HandPresence(a.ckpt, a.device, a.thr)

    rd = iio.get_reader(a.video)
    fps = rd.get_meta_data().get("fps", 30)
    frames = []
    for f in rd:
        if f.shape[1] > a.max_width:
            s = a.max_width / f.shape[1]
            f = cv2.resize(f, (a.max_width, round(f.shape[0] * s) // 2 * 2), interpolation=cv2.INTER_AREA)
        frames.append(f[..., :3])
    rd.close()
    p = det.predict(frames)
    ps = median_smooth(p, a.smooth)
    hand = ps >= a.thr

    scale = frames[0].shape[1] / 1280
    wr = iio.get_writer(a.out, fps=fps, codec="libx264", macro_block_size=2,
                        ffmpeg_params=["-crf", "24", "-preset", "slow", "-movflags", "+faststart"])
    for i, f in enumerate(frames):
        wr.append_data(draw(f, float(ps[i]), bool(hand[i]), ps[: i + 1], i, len(frames), scale))
    wr.close()
    with open(a.out.rsplit(".", 1)[0] + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "p_hand", "p_hand_smoothed", "hand_detected"])
        for i in range(len(p)):
            w.writerow([i, round(i / fps, 3), round(float(p[i]), 4), round(float(ps[i]), 4), int(hand[i])])
    print(f"{a.out}: {len(frames)} frames @ {fps:.1f} fps, hand in {hand.mean() * 100:.1f}% of frames")


if __name__ == "__main__":
    main()
