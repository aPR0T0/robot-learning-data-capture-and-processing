"""Inference speed of the hand-presence classifier, in frames per second.

  * model     : forward pass only (224x224 tensor already on the device)
  * frame     : resize + normalize a 1280x720 RGB frame + forward (what a live camera loop pays)
  * video     : decode a real video + frame (the end-to-end rate of infer_video.py without drawing)

    python benchmark.py [--video videos/salad.webm] [--device cuda|cpu] [--threads N]
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import imageio.v2 as iio
import numpy as np
import torch

from detector import DEFAULT_CKPT, HandPresence


def rate(fn, n_frames_per_call: int, warmup: int = 10, seconds: float = 5.0) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn()
        n += n_frames_per_call
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return n / (time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--video", default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    det = HandPresence(a.ckpt, a.device)
    dev = det.device
    hw = torch.cuda.get_device_name() if dev == "cuda" else f"{platform.processor() or 'cpu'}, {torch.get_num_threads()} threads"
    res = {"device": dev, "hardware": hw}

    frame = np.random.randint(0, 255, (720, 1280, 3), np.uint8)
    for bs in (1, 64) if dev == "cuda" else (1, 16):
        x = det.preprocess([frame] * bs)
        res[f"model_fps_batch{bs}"] = round(rate(lambda: det.forward(x), bs), 1)
        frames = [frame] * bs
        res[f"frame_fps_batch{bs}"] = round(rate(lambda: det.predict(frames, batch=bs), bs), 1)
    res["latency_ms_batch1"] = round(1000 / res["frame_fps_batch1"], 2)

    if a.video:
        t0, n, buf = time.perf_counter(), 0, []
        for f in iio.get_reader(a.video):
            buf.append(f)
            if len(buf) == 32:
                det.predict(buf, batch=32)
                n, buf = n + len(buf), []
        if buf:
            det.predict(buf)
            n += len(buf)
        res["video_end_to_end_fps"] = round(n / (time.perf_counter() - t0), 1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
